"""Rebuild the fine-tuning feature caches (`cache/*.pkl`) from the raw datasets.

The released models in `finetune/train/` were trained on precomputed feature caches
that are NOT shipped (they are ~630 MB). Instead, this module regenerates them from
the target-restricted subsets in `finetune/datasets/` plus the two frozen pretrained
encoders (ProtT5, MolT5) downloaded under `models/`.

Cache layout (per task), reproduced column-for-column from the original `*_v4`
builders so a rebuilt cache is drop-in for `common.data.load_task_cache`:

    [ ProtT5 1024 | MolT5 768 | MACCS 167 | label block | group_id | fold ]

    kcat          label block = [ log10(kcat) ]                 (label_col 1959)
    Km            label block = [ log10(Km) ]                   (label_col 1959)
    kcat_over_Km  label block = [ kcat, Km, log10(kcat/Km) ]    (label_col 1961)

`group_id` is the integer id of the (UniProtID, Substrate) group, so the delta
stream can centre each sample on its own target/substrate group.

Run from `finetune/train/`. Feature extraction can use CPU or CUDA:

    python -m common.gen_feats              # build whatever is missing
    python -m common.gen_feats --task kcat  # only one task
    python -m common.gen_feats --force      # rebuild even if the pkl exists
    python -m common.gen_feats --task kcat --device cpu
"""
import argparse
import importlib.util as ilu
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.tasks import ROOT, TASKS, task_cfg   # noqa: E402

# repo root = the directory that holds finetune/, models/, inference/
REPO = os.path.dirname(os.path.dirname(ROOT))
INFERENCE_DIR = os.path.join(REPO, "inference")
PROTT5_DIR = os.path.join(REPO, "models", "prot_t5_xl_uniref50")
MOLT5_DIR = os.path.join(REPO, "models", "molt5-base-smiles2caption")

LABEL_COLS = {
    "kcat": ["kcat(s^-1)"],
    "Km": ["Km(M)"],
    "kcat_over_Km": ["kcat(s^-1)", "Km(M)"],
}


def _load_inference_utils():
    """Load the shared feature extractors from inference/utils.py by path."""
    spec = ilu.spec_from_file_location("catapro_inference_utils",
                                       os.path.join(INFERENCE_DIR, "utils.py"))
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _log10(x):
    return np.log10(np.clip(np.asarray(x, dtype=np.float64), 1e-10, None)).astype(np.float32)


def label_block(task, df):
    """The task's label columns, in the exact order the original cache used."""
    for c in LABEL_COLS[task]:
        if c not in df.columns:
            raise KeyError(f"{task}: dataset is missing label column '{c}'")
    if task == "kcat":
        return [_log10(df["kcat(s^-1)"].values).reshape(-1, 1)]
    if task == "Km":
        return [_log10(df["Km(M)"].values).reshape(-1, 1)]
    if task == "kcat_over_Km":
        kcat = df["kcat(s^-1)"].values.astype(np.float32).reshape(-1, 1)
        Km = df["Km(M)"].values.astype(np.float32).reshape(-1, 1)
        activity = _log10(df["kcat(s^-1)"].values / (df["Km(M)"].values + 1e-10)).reshape(-1, 1)
        return [kcat, Km, activity]
    raise KeyError(f"unknown task '{task}'")


def build(task, force=False, utils=None, device=None):
    """(Re)build cache/<name>.pkl for one task. Returns the cache path."""
    cfg = task_cfg(task)
    cache_path, csv_path = cfg["cache"], cfg["data_csv"]
    if os.path.exists(cache_path) and not force:
        print(f"[gen_feats] {task}: cache exists, skipping ({cache_path})")
        return cache_path
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{task}: dataset not found: {csv_path}")
    if utils is None:
        utils = _load_inference_utils()

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    df = pd.read_csv(csv_path, index_col=0)
    sequences = df["Sequence"].to_numpy(copy=True)
    smiles = df["Smiles"].values

    print(f"[gen_feats] {task}: extracting ProtT5 from {csv_path}")
    prot_feats = utils.Seq_to_vec(sequences, PROTT5_DIR, device=device)
    print(f"[gen_feats] {task}: extracting MolT5")
    molt5_feats = utils.get_molT5_embed(smiles, MOLT5_DIR, device=device)
    print(f"[gen_feats] {task}: computing MACCS keys")
    macc_feats = utils.GetMACCSKeys(smiles)

    group_ids = df["UniProtID"].astype(str) + "__" + df["Substrate"].astype(str)
    uniq = group_ids.unique()
    g2i = {g: i for i, g in enumerate(uniq)}
    group_int = np.array([g2i[g] for g in group_ids])

    blocks = [prot_feats, molt5_feats, macc_feats] + label_block(task, df)
    data_array = np.concatenate(blocks, axis=1)
    final_df = pd.DataFrame(data_array, index=df.index)
    final_df["group_id"] = group_int
    final_df["fold"] = df["fold"].values.astype(np.int64)
    # A concurrent trainer must only see a complete pickle at the cache path.
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(cache_path), suffix=".pkl",
                                     delete=False) as cache_tmp:
        temp_path = cache_tmp.name
    try:
        final_df.to_pickle(temp_path)
        os.replace(temp_path, cache_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    print(f"[gen_feats] {task}: wrote {final_df.shape} -> {cache_path}")
    return cache_path


def ensure(task, force=False, device=None):
    """Build `task`'s cache only if it is missing (used by common.train)."""
    return build(task, force=force, device=device)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default=None, choices=sorted(TASKS),
                    help="only this task; default = all three")
    ap.add_argument("--force", action="store_true", help="rebuild even if a cache exists")
    ap.add_argument("--device", help="PyTorch device (default: CUDA if available, otherwise CPU)")
    a = ap.parse_args()
    tasks = [a.task] if a.task else ["kcat", "Km", "kcat_over_Km"]
    utils = _load_inference_utils()
    for task in tasks:
        build(task, force=a.force, utils=utils, device=a.device)


if __name__ == "__main__":
    main()
