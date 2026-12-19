"""Loss registry. All ranking terms act per group (mutation target).

`group_idx_list` is a list of 1-D LongTensors holding the batch-local indices of
each group, exactly like `training/kcat_v4/training.py::compute_group_indices`.
"""
import torch as th
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["rmse_loss", "pairwise_hinge", "listnet", "lambdarank", "soft_spearman",
           "wt_anchored", "LOSS_FNS", "LOSS_RECIPES", "resolve_recipe"]


class RMSELoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.mse = nn.MSELoss()
        self.eps = eps

    def forward(self, y_true, y_pred):
        return th.sqrt(self.mse(y_true, y_pred) + self.eps)


_rmse = RMSELoss()


def rmse_loss(pred, label, group_idx_list=None, **kw):
    return _rmse(label, pred)


def pairwise_hinge(pred, label, group_idx_list, margin_scale=0.5, **kw):
    """v4's adaptive-margin hinge: margin = margin_scale * (label_gap)."""
    total = th.tensor(0.0, device=pred.device)
    n = 0
    for idx in group_idx_list:
        if len(idx) < 2:
            continue
        gp, gl = pred[idx], label[idx]
        for i in range(len(idx)):
            for j in range(len(idx)):
                diff = gl[i] - gl[j]
                if diff > 1e-6:
                    margin = margin_scale * diff
                    total = total + th.clamp(-(gp[i] - gp[j]) + margin, min=0)
                    n += 1
    return total / max(n, 1) if n > 0 else th.tensor(0.0, device=pred.device)


def listnet(pred, label, group_idx_list, tau=1.0, **kw):
    """Group-wise ListNet: KL(softmax(label/tau) || softmax(pred/tau))."""
    total = th.tensor(0.0, device=pred.device)
    n = 0
    for idx in group_idx_list:
        if len(idx) < 2:
            continue
        s, y = pred[idx], label[idx]
        p_true = F.softmax(y / tau, dim=0)
        logp_pred = F.log_softmax(s / tau, dim=0)
        total = total - (p_true * logp_pred).sum()
        n += 1
    return total / max(n, 1) if n > 0 else th.tensor(0.0, device=pred.device)


def lambdarank(pred, label, group_idx_list, sigma=1.0, **kw):
    """LambdaRank with |delta-NDCG| pair weights (positions from the predicted order)."""
    total = th.tensor(0.0, device=pred.device)
    n = 0
    for idx in group_idx_list:
        m = len(idx)
        if m < 2:
            continue
        s, y = pred[idx], label[idx]
        gain = th.pow(2.0, y) - 1.0
        with th.no_grad():
            order = th.argsort(s, descending=True)
            pos = th.empty_like(order)
            pos[order] = th.arange(m, device=s.device)
            disc = 1.0 / th.log2(pos.float() + 2.0)
        gi = gain.unsqueeze(1)
        gj = gain.unsqueeze(0)
        di = disc.unsqueeze(1)
        dj = disc.unsqueeze(0)
        dndcg = (gi * di - gj * dj).abs()
        mask = (y.unsqueeze(1) > y.unsqueeze(0)).float()
        sdiff = s.unsqueeze(1) - s.unsqueeze(0)          # s_i - s_j
        pair = F.softplus(-sigma * sdiff)                # want s_i > s_j
        total = total + (mask * dndcg * pair).sum()
        n += int(mask.sum().item())
    return total / max(n, 1) if n > 0 else th.tensor(0.0, device=pred.device)


def _soft_rank(x, tau):
    d = (x.unsqueeze(1) - x.unsqueeze(0)) / tau
    return th.sigmoid(d).sum(dim=1)


def soft_spearman(pred, label, group_idx_list, tau=0.1, eps=1e-8, **kw):
    """Differentiable Spearman: maximise Pearson corr of soft ranks -> minimise -corr."""
    total = th.tensor(0.0, device=pred.device)
    n = 0
    for idx in group_idx_list:
        if len(idx) < 3:
            continue
        s, y = pred[idx], label[idx]
        rs = _soft_rank(s, tau)
        ry = _soft_rank(y, tau)
        a = rs - rs.mean()
        b = ry - ry.mean()
        denom = th.sqrt((a * a).sum() * (b * b).sum()) + eps
        total = total - (a * b).sum() / denom
        n += 1
    return total / max(n, 1) if n > 0 else th.tensor(0.0, device=pred.device)


def wt_anchored(pred, label, group_idx_list, **kw):
    """Group-mean anchored centred MSE (no WT in these datasets)."""
    total = th.tensor(0.0, device=pred.device)
    n = 0
    for idx in group_idx_list:
        if len(idx) < 2:
            continue
        gl, gp = label[idx], pred[idx]
        total = total + ((gp - gp.mean()) - (gl - gl.mean())).pow(2).mean()
        n += 1
    return total / max(n, 1) if n > 0 else th.tensor(0.0, device=pred.device)


LOSS_FNS = {
    "rmse": rmse_loss,
    "pairwise_hinge": pairwise_hinge,
    "listnet": listnet,
    "lambdarank": lambdarank,
    "soft_spearman": soft_spearman,
    "wt_anchored": wt_anchored,
}

# name -> {loss_key: weight}. Method directory names derive from these.
LOSS_RECIPES = {
    "composite_hinge": {"rmse": 1.0, "pairwise_hinge": 2.0},
    "lambdarank": {"rmse": 1.0, "lambdarank": 2.0},
    "soft_spearman": {"rmse": 1.0, "soft_spearman": 2.0},
    "listnet": {"rmse": 1.0, "listnet": 2.0},
    "wt_anchored": {"rmse": 1.0, "wt_anchored": 2.0},
}

# which recipe keys count as "ranking" terms (turned off during warmup)
RANK_KEYS = {"pairwise_hinge", "lambdarank", "soft_spearman", "listnet", "wt_anchored"}


def resolve_recipe(name):
    if name not in LOSS_RECIPES:
        raise KeyError(f"unknown loss recipe '{name}'; choose from {sorted(LOSS_RECIPES)}")
    return dict(LOSS_RECIPES[name])


def compute_loss(pred, label, group_idx_list, recipe, warmup=False, **kwargs):
    """Weighted sum of the recipe terms.

    warmup=True drops every ranking term (keeps only the global RMSE), so a freshly
    initialised residual stream is not pushed around by the global-scale gradient.
    """
    total = th.tensor(0.0, device=pred.device)
    for key, w in recipe.items():
        if warmup and key in RANK_KEYS:
            continue
        total = total + w * LOSS_FNS[key](pred, label, group_idx_list, **kwargs)
    return total
