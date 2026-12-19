"""Unified trainer for kcat / Km / kcat_over_Km.

Run from `finetune/train/` (or via `run.py <phase>`, which fills these in):

    python -m common.train --task kcat --family dual_residual_stabilized \
        --loss lambdarank --seed 42 --method dual_residual_stabilized__lambdarank \
        --cache cache/kcat_mutant_feats_log10.pkl \
        --data_csv ../datasets/kcat_mutant.csv \
        --label_col 1959 --pretrained_abs ../../models/kcat_models/0_bestmodel.pth \
        --outdir kcat/dual_residual_stabilized__lambdarank --device cuda:0

`--cache` is rebuilt automatically on first run (see common.gen_feats). Writes into
--outdir: model.pth (selected), startmodel.pth (fold-0 start), log.csv,
metrics.json, run_config.json.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import torch as th

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import data as D                       # noqa: E402
from common import gen_feats                       # noqa: E402
from common import metrics as M                    # noqa: E402
from common.losses import compute_loss, resolve_recipe  # noqa: E402
from common.model import ActivityModel, DualStreamRegressor  # noqa: E402
from common.select import Selector                 # noqa: E402


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)


def build_model(args):
    if args.task in ("kcat", "Km"):
        model = DualStreamRegressor(use_delta=args.use_delta, stabilized=args.stabilized,
                                    delta_max=args.delta_max)
        if args.pretrained_abs:
            miss, unexp = model.load_state_dict(
                th.load(args.pretrained_abs, map_location="cpu"), strict=False)
            print(f"[Init] absolute stream <- {os.path.basename(args.pretrained_abs)} "
                  f"(missing={len(miss)} unexpected={len(unexp)})")
        model = model.to(args.device)
        model.freeze_absolute()
        return model

    # ---- kcat_over_Km: frozen new sub-models + trainable fusion residual head ----
    if not (args.kcat_ckpt and args.Km_ckpt):
        raise SystemExit("kcat_over_Km needs --kcat_ckpt and --Km_ckpt (new fine-tuned models)")
    kcat_m = DualStreamRegressor(use_delta=args.use_delta, stabilized=args.stabilized,
                                 delta_max=args.delta_max)
    kcat_m.load_state_dict(th.load(args.kcat_ckpt, map_location="cpu"), strict=True)
    Km_m = DualStreamRegressor(use_delta=args.use_delta, stabilized=args.stabilized,
                               delta_max=args.delta_max)
    Km_m.load_state_dict(th.load(args.Km_ckpt, map_location="cpu"), strict=True)
    print(f"[Init] sub-models <- {args.kcat_ckpt} | {args.Km_ckpt}")
    model = ActivityModel(kcat_m, Km_m, alpha=args.alpha, stabilized=args.stabilized,
                          delta_max=args.delta_max)
    if args.activity_abs:
        miss, unexp = model.load_state_dict(
            th.load(args.activity_abs, map_location="cpu"), strict=False)
        print(f"[Init] fusion head <- {os.path.basename(args.activity_abs)} "
              f"(missing={len(miss)} unexpected={len(unexp)})")
    # the activity checkpoint also carries old single-task sub-models: restore the new ones
    model.kcat_model.load_state_dict(th.load(args.kcat_ckpt, map_location="cpu"), strict=True)
    model.Km_model.load_state_dict(th.load(args.Km_ckpt, map_location="cpu"), strict=True)
    model = model.to(args.device)
    model.freeze_absolute()
    return model


def forward_batch(model, task, data, gids, device):
    ezy, sbt, label, gidx, delta = D.split_batch(data, gids, device)
    if task == "kcat_over_Km":
        _, _, pred = model(ezy, sbt, delta)
    else:
        pred = model(ezy, sbt, delta)
    return pred.ravel(), label, gidx


def train_epoch(model, task, loader, optimizer, device, recipe, warmup, grad_clip):
    model.train()
    model.freeze_absolute()          # re-assert: frozen BN stays in eval
    tot, n = 0.0, 0
    for data, gids in loader:
        pred, label, gidx = forward_batch(model, task, data, gids, device)
        if len(label) <= 1:
            continue
        loss = compute_loss(pred, label, gidx, recipe, warmup=warmup)
        optimizer.zero_grad()
        loss.backward()
        if grad_clip and grad_clip > 0:
            th.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], grad_clip)
        optimizer.step()
        tot += float(loss.item())
        n += 1
    return tot / max(n, 1)


def evaluate_split(model, task, feats, labels, gids, device):
    delta = D.val_delta_context(feats, gids)
    pred = D.predict_array(model, feats, delta, task, device=device)
    return (pred,
            M.target_metrics(labels, pred, gids),
            M.global_metrics(labels, pred))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["kcat", "Km", "kcat_over_Km"])
    ap.add_argument("--family", required=True)
    ap.add_argument("--loss", required=True)
    ap.add_argument("--method", required=True, help="directory name (method-based)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", required=True)

    ap.add_argument("--cache", required=True)
    ap.add_argument("--data_csv", default=None)
    ap.add_argument("--label_col", type=int, required=True)
    ap.add_argument("--pretrained_abs", default=None)
    ap.add_argument("--activity_abs", default=None)
    ap.add_argument("--kcat_ckpt", default=None)
    ap.add_argument("--Km_ckpt", default=None)

    ap.add_argument("--use_delta", type=int, default=1)
    ap.add_argument("--stabilized", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--delta_max", type=float, default=2.0)

    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--alpha_global", type=float, default=1.0)
    ap.add_argument("--warmup_epochs", type=int, default=2)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--min_delta", type=float, default=0.001)
    ap.add_argument("--pcc_tol_soft", type=float, default=0.03)
    ap.add_argument("--w_mPCC", type=float, default=1.0)
    ap.add_argument("--w_mSCC", type=float, default=1.0)
    ap.add_argument("--w_mRankAcc", type=float, default=1.0)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    args.use_delta = bool(args.use_delta)
    args.stabilized = bool(args.stabilized)
    os.makedirs(args.outdir, exist_ok=True)
    set_seed(args.seed)
    recipe = resolve_recipe(args.loss)
    weights = (args.w_mPCC, args.w_mSCC, args.w_mRankAcc)

    print("=" * 78)
    print(f"{args.task} | {args.method} | family={args.family} loss={args.loss} seed={args.seed}")
    print(f"use_delta={args.use_delta} stabilized={args.stabilized} lr={args.lr} "
          f"epochs={args.epochs} patience={args.patience} warmup={args.warmup_epochs}")
    print(f"device={args.device} recipe={recipe} score_weights={weights}")
    print("=" * 78)

    # first run in a fresh checkout: rebuild this task's feature cache from the
    # raw finetune/datasets/ subset and the two frozen encoders on the requested device.
    if not os.path.exists(args.cache):
        print(f"[Cache] {args.cache} not found -> rebuilding via common.gen_feats")
        gen_feats.ensure(args.task, device=args.device)
        if not os.path.exists(args.cache):
            raise FileNotFoundError(
                f"cache still missing after rebuild: {args.cache} "
                f"(gen_feats writes {gen_feats.task_cfg(args.task)['cache']})")

    feats, labels, gids, folds = D.load_task_cache(args.cache, args.label_col)
    train_loader, _, _, n_tr, n_va = D.make_loaders(
        feats, labels, gids, folds, args.fold, args.batch_size, args.num_workers)
    val_mask = folds == args.fold
    vf, vl, vg = feats[val_mask], labels[val_mask], gids[val_mask]
    print(f"[Split] fold {args.fold}: train={n_tr} val={n_va}")

    model = build_model(args)
    print(f"[Trainable] {model.trainable_names()}")
    optimizer = th.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)

    th.save(model.state_dict(), os.path.join(args.outdir, "startmodel.pth"))

    # ---- Before (fold-0 start) ----
    _, b_tgt, b_glob = evaluate_split(model, args.task, vf, vl, vg, args.device)
    print(f"[Before] mPCC={b_tgt['mPCC']:.4f} mSCC={b_tgt['mSCC']:.4f} "
          f"mRankAcc={b_tgt['mRankAcc']:.4f} | PCC={b_glob['PCC']:.4f} SCC={b_glob['SCC']:.4f} "
          f"RMSE={b_glob['RMSE']:.4f} ({b_tgt['n_groups']} targets)")

    selector = Selector(baseline_pcc=b_glob["PCC"], pcc_tol_soft=args.pcc_tol_soft,
                        min_delta=args.min_delta, weights=weights,
                        baseline_score=M.composite(b_tgt, *weights))
    print(f"[Guard] soft PCC floor = {selector.pcc_floor():.5f} | "
          f"start composite = {selector.baseline_score:.5f}")

    records = []
    for epoch in range(args.epochs):
        warmup = epoch < args.warmup_epochs
        tr_loss = train_epoch(model, args.task, train_loader, optimizer, args.device,
                              recipe, warmup, args.grad_clip)
        _, v_tgt, v_glob = evaluate_split(model, args.task, vf, vl, vg, args.device)
        scale = getattr(model, "scale_value", lambda: 0.0)()
        accepted, reason, score, guard_ok = selector.consider(epoch, model, v_tgt, v_glob)
        print(f"Epoch {epoch:3d} | loss={tr_loss:.4f} scale={scale:.4f} | "
              f"mPCC={v_tgt['mPCC']:.4f} mSCC={v_tgt['mSCC']:.4f} "
              f"mRankAcc={v_tgt['mRankAcc']:.4f} | PCC={v_glob['PCC']:.4f} "
              f"RMSE={v_glob['RMSE']:.4f} | score={score:.4f} "
              f"{'[*] saved' if accepted else '[-] ' + reason}")
        records.append(dict(epoch=epoch, train_loss=tr_loss, scale=scale,
                            mPCC=v_tgt["mPCC"], mSCC=v_tgt["mSCC"], mRankAcc=v_tgt["mRankAcc"],
                            gRankAcc=v_tgt["gRankAcc"], n_groups=v_tgt["n_groups"],
                            PCC=v_glob["PCC"], SCC=v_glob["SCC"], R2=v_glob["R2"],
                            RMSE=v_glob["RMSE"], score=score,
                            guard_ok=int(guard_ok), accepted=int(accepted)))
        pd.DataFrame(records).to_csv(os.path.join(args.outdir, "log.csv"),
                                     index=False, float_format="%.5f")
        if (epoch - selector.best_epoch if selector.accepted_any else
                epoch - selector.fb_epoch) >= args.patience:
            print(f"[EarlyStop] no composite gain for {args.patience} epochs.")
            break

    state, epoch, a_tgt, a_glob, score, fallback = selector.final()
    if state is None:
        raise SystemExit("no epoch was ever evaluated")
    model.load_state_dict(state)
    th.save(state, os.path.join(args.outdir, "model.pth"))

    # re-evaluate the saved checkpoint so metrics.json describes exactly that file
    _, a_tgt, a_glob = evaluate_split(model, args.task, vf, vl, vg, args.device)
    metrics = dict(task=args.task, method=args.method, family=args.family, loss=args.loss,
                   seed=args.seed, fold=args.fold, after_epoch=int(epoch),
                   fallback=bool(fallback), score=float(score), score_weights=list(weights),
                   delta_scale=float(getattr(model, "scale_value", lambda: 0.0)()),
                   trainable=model.trainable_names(),
                   before=dict(target=b_tgt, global_=b_glob),
                   after=dict(target=a_tgt, global_=a_glob),
                   pcc_floor=selector.pcc_floor(), n_val=int(n_va))
    with open(os.path.join(args.outdir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    with open(os.path.join(args.outdir, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2, default=str)

    print("=" * 78)
    print(f"[After ] epoch={epoch} fallback={fallback} scale={metrics['delta_scale']:.4f}")
    print(f"  mPCC     {b_tgt['mPCC']:.4f} -> {a_tgt['mPCC']:.4f}  "
          f"(d={a_tgt['mPCC'] - b_tgt['mPCC']:+.4f})")
    print(f"  mSCC     {b_tgt['mSCC']:.4f} -> {a_tgt['mSCC']:.4f}  "
          f"(d={a_tgt['mSCC'] - b_tgt['mSCC']:+.4f})")
    print(f"  mRankAcc {b_tgt['mRankAcc']:.4f} -> {a_tgt['mRankAcc']:.4f}  "
          f"(d={a_tgt['mRankAcc'] - b_tgt['mRankAcc']:+.4f})")
    print(f"  PCC      {b_glob['PCC']:.4f} -> {a_glob['PCC']:.4f}  "
          f"(d={a_glob['PCC'] - b_glob['PCC']:+.4f})")
    print(f"[Saved] {os.path.join(args.outdir, 'model.pth')}")
    print("=" * 78)


if __name__ == "__main__":
    main()
