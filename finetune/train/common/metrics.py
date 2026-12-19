"""Per-target and global metrics.

Metric definitions are copied verbatim from training/kcat_v4/{training,utils}.py so
that numbers are directly comparable with the manuscript / evaluation/compare_one.py:

  * per-target PCC / SCC  : mean over groups (>=2 variants, both stds > 1e-12)
  * per-target RankAcc    : mean over groups of pairwise accuracy, ties skipped
                            (|y_i - y_j| < 1e-8 contribute nothing)
  * global PCC/SCC/R2/RMSE: computed on the flat (un-grouped) arrays
"""
import numpy as np
from scipy.stats import rankdata


def rmse(y_true, y_pred):
    return np.sqrt(np.mean(np.square(np.asarray(y_pred) - np.asarray(y_true)), axis=-1))


def pcc(y_true, y_pred):
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    fsp = y_pred - np.mean(y_pred)
    fst = y_true - np.mean(y_true)
    return np.mean(fsp * fst) / (np.std(y_pred) * np.std(y_true))


def scc(y_true, y_pred):
    return pcc(rankdata(y_true), rankdata(y_pred))


def r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    denom = np.sum(np.square(y_true - np.mean(y_true)))
    return 1 - np.sum(np.square(y_true - y_pred)) / denom


def evaluate(y_true, y_pred):
    """Global metrics, index order = (PCC, SCC, R2, RMSE) -- matches utils.evaluate."""
    return pcc(y_true, y_pred), scc(y_true, y_pred), r2(y_true, y_pred), rmse(y_true, y_pred)


def pairwise_rank_acc(y_true, y_pred):
    n = len(y_true)
    if n < 2:
        return float("nan"), 0
    correct = total = 0
    for i in range(n):
        for j in range(i + 1, n):
            if abs(y_true[i] - y_true[j]) < 1e-8:
                continue
            total += 1
            if (y_true[i] > y_true[j]) == (y_pred[i] > y_pred[j]):
                correct += 1
    return (correct / total if total > 0 else float("nan")), total


def _group_masks(groups):
    groups = np.asarray(groups)
    for g in np.unique(groups):
        yield g, (groups == g)


def per_target_pcc_scc(y_true, y_pred, groups):
    """Mean over targets of PCC and SCC (skips degenerate groups)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    pcc_l, scc_l = [], []
    for _, m in _group_masks(groups):
        if m.sum() < 2:
            continue
        gt, gp = y_true[m], y_pred[m]
        if np.std(gt) < 1e-12 or np.std(gp) < 1e-12:
            continue
        pcc_l.append(pcc(gt, gp))
        scc_l.append(scc(gt, gp))
    if not pcc_l:
        return float("nan"), float("nan"), 0
    return float(np.mean(pcc_l)), float(np.mean(scc_l)), len(pcc_l)


def per_target_rankacc(y_true, y_pred, groups):
    """Mean over targets of pairwise RankAcc, plus the global (flat) RankAcc."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    acc_l = []
    for _, m in _group_masks(groups):
        if m.sum() < 2:
            continue
        a, n = pairwise_rank_acc(y_true[m], y_pred[m])
        if n > 0:
            acc_l.append(a)
    per_grp = float(np.mean(acc_l)) if acc_l else float("nan")
    glob, _ = pairwise_rank_acc(y_true, y_pred)
    return per_grp, float(glob), len(acc_l)


def target_metrics(y_true, y_pred, groups):
    """The three optimisation targets + supporting counts."""
    m_pcc, m_scc, n_g = per_target_pcc_scc(y_true, y_pred, groups)
    m_rank, g_rank, _ = per_target_rankacc(y_true, y_pred, groups)
    return {"mPCC": m_pcc, "mSCC": m_scc, "mRankAcc": m_rank,
            "gRankAcc": g_rank, "n_groups": n_g}


def global_metrics(y_true, y_pred):
    _pcc, _scc, _r2, _rmse = evaluate(y_true, y_pred)
    return {"PCC": float(_pcc), "SCC": float(_scc), "R2": float(_r2), "RMSE": float(_rmse)}


def composite(target, w_pcc=1.0, w_scc=1.0, w_rank=1.0):
    """Selection score: weight the three per-target objectives (NaN -> 0)."""
    def _g(k):
        v = target.get(k, float("nan"))
        return 0.0 if (v is None or np.isnan(v)) else float(v)
    return w_pcc * _g("mPCC") + w_scc * _g("mSCC") + w_rank * _g("mRankAcc")
