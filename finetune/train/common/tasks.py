"""Per-task constants. All paths are relative to `finetune/train/` (ROOT below).

The released absolute stream is released per fold (`{fold}_bestmodel.pth`), so the
base model is a template: `task_cfg(task, fold=k)` picks fold k's checkpoint. The
default fold=0 reproduces the original single-fold behaviour exactly.

The CataPro-v2 layout keeps the training subsets and the base models *outside* this
package (top level of the repo), so `data_csv` / `test_csv` point at
`../datasets/` and the base checkpoints at `../../models/`. The feature
caches (`cache/`) and the external-eval caches (`eval_cache/`) stay inside
`finetune/train/`; `cache/*.pkl` is rebuilt on first run by `common.gen_feats`.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TASKS = {
    # single-task: released absolute stream is this fold's start
    "kcat": dict(
        cache="cache/kcat_mutant_feats_log10.pkl",
        data_csv="../datasets/kcat_mutant.csv",
        label_col=1959,                     # last label column of the kcat cache
        label_name="log10_kcat",
        pretrained_abs="../../models/kcat_models/{fold}_bestmodel.pth",
        test_csv="../datasets/mut_kcat.csv",
        eval_cache="eval_cache/mut_kcat_eval.pkl",
        true_col="true_log10_kcat",
        pred_col="pred_log10_kcat",
        lr=5e-5,
    ),
    "Km": dict(
        cache="cache/Km_mutant_feats_log10.pkl",
        data_csv="../datasets/Km_mutant.csv",
        label_col=1959,
        label_name="log10_Km",
        pretrained_abs="../../models/Km_models/{fold}_bestmodel.pth",
        test_csv="../datasets/mut_Km.csv",
        eval_cache="eval_cache/mut_Km_eval.pkl",
        true_col="true_log10_Km",
        pred_col="pred_log10_Km",
        lr=5e-5,
    ),
    # kcat/Km: base = new kcat + new Km sub-models; fusion head from the released act model
    "kcat_over_Km": dict(
        cache="cache/kcat-over-Km_mutant_feats_log10.pkl",
        data_csv="../datasets/kcat-over-Km_mutant.csv",
        label_col=1961,                     # log10(kcat/Km) is the last numeric column
        label_name="log10_kcat_over_Km",
        pretrained_abs=None,
        activity_abs="../../models/act_models/{fold}_bestmodel.pth",
        test_csv="../datasets/mut_kcat_over_Km.csv",
        eval_cache="eval_cache/mut_kcat_over_Km_eval.pkl",
        true_col="true_log10_kcat_over_Km",
        pred_col="pred_log10_kcat_over_Km",
        lr=1e-5,
    ),
}


def task_cfg(task, fold=0):
    if task not in TASKS:
        raise KeyError(f"unknown task '{task}'; choose from {sorted(TASKS)}")
    cfg = dict(TASKS[task])
    cfg["task"] = task
    for key in ("cache", "data_csv", "test_csv", "eval_cache"):
        cfg[key] = os.path.join(ROOT, cfg[key])
    for key in ("pretrained_abs", "activity_abs"):
        if cfg.get(key):
            cfg[key] = os.path.join(ROOT, cfg[key].format(fold=int(fold)))
    # outputs live under <task>/<method>/ (or cv/<task>/<method>/)
    cfg["task_dir"] = os.path.join(ROOT, task)
    return cfg
