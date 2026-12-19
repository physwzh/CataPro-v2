"""Model selection: per-target composite first, global PCC as a SOFT constraint.

This is the fix for the Km "Delta == 0" bug in the old trainer, where `best_path`
was written *before* training and every epoch was rejected by a hard global-PCC
guard, so the released checkpoint equalled the fold-0 start.

Here:
  * no checkpoint is written before training;
  * `best_score` is seeded with the fold-0 start's composite, so an epoch must
    BEAT the start -- merely passing the PCC guard is not enough. Otherwise the
    very first guard-passing epoch would be "accepted" even when it is worse
    than the start on all three per-target objectives.
  * the in-memory best state is updated only when an epoch passes:
        score > start_score + min_delta   AND   gPCC >= baseline_PCC - pcc_tol_soft
  * if NO epoch passes, the best-composite epoch is saved as a fallback, flagged
    `fallback=True` -- guaranteeing the checkpoint is a genuine fine-tune.
"""
import copy

import numpy as np

from .metrics import composite


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


class Selector:
    def __init__(self, baseline_pcc, pcc_tol_soft=0.03, min_delta=1e-3,
                 weights=(1.0, 1.0, 1.0), baseline_score=-np.inf):
        self.baseline_pcc = float(baseline_pcc)
        self.pcc_tol_soft = float(pcc_tol_soft)
        self.min_delta = float(min_delta)
        self.weights = weights

        self.baseline_score = float(baseline_score)
        self.best_score = float(baseline_score)
        self.best_epoch = -1
        self.best_state = None
        self.best_metrics = None
        self.best_global = None
        self.accepted_any = False

        # best composite irrespective of the guard (fallback source)
        self.fb_score = -np.inf
        self.fb_epoch = -1
        self.fb_state = None
        self.fb_metrics = None
        self.fb_global = None

    def pcc_floor(self):
        return self.baseline_pcc - self.pcc_tol_soft

    def consider(self, epoch, model, target, glob):
        score = composite(target, *self.weights)
        guard_ok = glob["PCC"] >= self.pcc_floor()

        if score > self.fb_score:
            self.fb_score, self.fb_epoch = score, epoch
            self.fb_state = _cpu_state(model)
            self.fb_metrics, self.fb_global = dict(target), dict(glob)

        if guard_ok and score > self.best_score + self.min_delta:
            self.best_score, self.best_epoch = score, epoch
            self.best_state = _cpu_state(model)
            self.best_metrics, self.best_global = dict(target), dict(glob)
            self.accepted_any = True
            return True, "accepted", score, guard_ok
        return False, ("pcc guard" if not guard_ok else "no composite gain"), score, guard_ok

    def final(self):
        """(state_dict, epoch, metrics, glob, score, fallback)"""
        if self.accepted_any:
            return (self.best_state, self.best_epoch, self.best_metrics,
                    self.best_global, self.best_score, False)
        return (self.fb_state, self.fb_epoch, self.fb_metrics,
                self.fb_global, self.fb_score, True)
