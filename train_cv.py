"""
train_cv.py — Step 2: re-run every model with clean model selection and save
everything the statistics and XAI steps need.

What changed versus the submitted code (see the revision plan, "Before you start"):
  * Early stopping uses an INNER validation set of training subjects
    (15% by default). The test fold is evaluated once, after training.
  * Each run is repeated over 3 seeds (seed 0 = the original GroupKFold split).
  * Saved per (seed, fold): best checkpoint, per-window and per-recording
    probabilities, and metrics. Re-running the same command resumes.

Protocols
  disjoint          subject-disjoint 5-fold CV (the paper's protocol)
  segment_shuffled  windows shuffled into folds ignoring subject/recording:
                    test windows come from recordings also seen in training.
                    This is the within-TUABEXB protocol contrast for Comment 1.4
                    and the "non-disjoint" model for the t-SNE/UMAP comparison.

Usage
  python train_cv.py --exp EEGNet_z   --protocol disjoint
  python train_cv.py --exp EEGNet_noz --protocol disjoint
  python train_cv.py --exp EEGNet_z   --protocol segment_shuffled
  python train_cv.py --exp Wang2020   --protocol disjoint --seeds 0
  (or call run_experiment(...) from the driver notebook)
"""
from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import (CFG, binary_metrics, inner_validation_subjects, save_json,
                    set_seed, subject_folds)
from data_cache import WindowCache
from models import EXPERIMENTS, adapt_input, build_model, model_inputs

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_CACHE = None


def get_cache(cfg=CFG) -> WindowCache:
    global _CACHE
    if _CACHE is None:
        t = time.time()
        _CACHE = WindowCache(cfg)
        print(f"Cache loaded: {len(_CACHE)} windows, {_CACHE.records.shape[0]} records, "
              f"{_CACHE.records['subject'].nunique()} subjects ({time.time() - t:.0f}s)")
    return _CACHE


def run_name(exp_name: str, protocol: str) -> str:
    return f"{exp_name}__{protocol}"


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def make_splits(cache: WindowCache, protocol: str, seed: int, cfg=CFG):
    """Yield (fold, train_windows, val_windows, test_windows) as index arrays."""
    widx = cache.index
    if protocol == "disjoint":
        rec = cache.records
        fold_of_rec = subject_folds(rec, cfg.n_folds, seed)
        fold_of_win = pd.Series(fold_of_rec, index=rec["record"]).loc[widx["record"]].values
        for k in range(cfg.n_folds):
            test = np.where(fold_of_win == k)[0]
            train_all = np.where(fold_of_win != k)[0]
            val_subj = inner_validation_subjects(widx["subject"].values[train_all],
                                                 cfg.inner_val_frac, seed * 100 + k)
            is_val = widx["subject"].values[train_all].astype(object)
            is_val = np.array([s in val_subj for s in is_val])
            yield k, train_all[~is_val], train_all[is_val], test
    elif protocol == "segment_shuffled":
        from sklearn.model_selection import StratifiedKFold
        y = widx["label"].values
        skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=seed)
        rng = np.random.RandomState(seed)
        for k, (train_all, test) in enumerate(skf.split(np.zeros(len(y)), y)):
            perm = rng.permutation(train_all)
            n_val = int(round(cfg.inner_val_frac * len(perm)))
            yield k, perm[n_val:], perm[:n_val], test
    else:
        raise ValueError(f"Unknown protocol {protocol!r}")


# ---------------------------------------------------------------------------
# Batching straight from the RAM cache
# ---------------------------------------------------------------------------
def make_inputs(cache, b, exp):
    """Tensors for model.forward(*inputs), in the order the model declares."""
    out = []
    for name in model_inputs(exp):
        if name == "raw":
            x, _ = adapt_input(cache.X(b, zscore=exp["zscore"]), exp, cache.sfreq)
            out.append(torch.from_numpy(x))
        else:
            out.append(torch.from_numpy(cache.feat(name, b)))
    return out


def batches(cache, idx, exp, batch_size, shuffle, rng=None):
    idx = np.asarray(idx)
    if shuffle:
        idx = idx[rng.permutation(len(idx))]
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        y = torch.from_numpy(cache.index["label"].values[b]).long()
        yield b, make_inputs(cache, b, exp), y


def _to(xs):
    return [x.to(DEVICE, non_blocking=True) for x in xs]


@torch.no_grad()
def predict(model, cache, idx, exp, batch_size=512):
    """Probability of class 1 (abnormal) per cached window."""
    model.eval()
    out = np.empty(len(idx), dtype=np.float32)
    pos = 0
    for b, xs, _ in batches(cache, idx, exp, batch_size, shuffle=False):
        out[pos:pos + len(b)] = torch.softmax(model(*_to(xs)).float(), 1)[:, 1].cpu().numpy()
        pos += len(b)
    return out


def mean_loss(model, cache, idx, exp, crit, batch_size=512):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for _, xs, y in batches(cache, idx, exp, batch_size, shuffle=False):
            tot += crit(model(*_to(xs)), y.to(DEVICE)).item() * len(y)
            n += len(y)
    return tot / max(n, 1)


def train_fold(exp, cache, tr, va, seed, cfg=CFG, verbose=True):
    set_seed(seed)
    model = build_model(exp, cache.sfreq).to(DEVICE)
    params = model.param_groups(exp["lr"]) if hasattr(model, "param_groups") else model.parameters()
    if exp["optimizer"] == "SGD":
        opt = torch.optim.SGD(params, lr=exp["lr"], momentum=0.9)
    else:
        opt = torch.optim.Adam(params, lr=exp["lr"])
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
             if exp.get("scheduler") == "plateau" else None)
    crit = nn.CrossEntropyLoss()
    rng = np.random.RandomState(seed)
    best, best_state, wait, best_epoch = np.inf, None, 0, 0
    for epoch in range(cfg.epochs):
        model.train()
        for _, xs, y in batches(cache, tr, exp, exp["batch_size"], shuffle=True, rng=rng):
            opt.zero_grad(set_to_none=True)
            loss = crit(model(*_to(xs)), y.to(DEVICE, non_blocking=True))
            loss.backward()
            opt.step()
        vl = mean_loss(model, cache, va, exp, crit)
        if sched is not None:
            sched.step(vl)
        if vl < best - 1e-4:
            best, best_state, wait, best_epoch = vl, copy.deepcopy(model.state_dict()), 0, epoch + 1
        else:
            wait += 1
            if wait >= cfg.patience:
                break
        if verbose and (epoch + 1) % 10 == 0:
            print(f"    epoch {epoch + 1:3d}  inner-val loss {vl:.4f}  (best {best:.4f} @ {best_epoch})")
    model.load_state_dict(best_state)
    return model, {"best_val_loss": best, "best_epoch": best_epoch, "epochs_run": epoch + 1}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run_experiment(exp_name: str, protocol: str = "disjoint", seeds=None, cfg=CFG,
                   folds=None, verbose=True):
    exp = dict(EXPERIMENTS[exp_name])
    seeds = cfg.seeds if seeds is None else seeds
    cache = get_cache(cfg)
    out = os.path.join(cfg.runs_dir, run_name(exp_name, protocol))
    os.makedirs(out, exist_ok=True)
    save_json({"experiment": exp_name, "protocol": protocol, **exp,
               "inner_val_frac": cfg.inner_val_frac, "epochs": cfg.epochs,
               "patience": cfg.patience}, os.path.join(out, "run_config.json"))
    widx = cache.index

    for seed in seeds:
        for k, tr, va, te in make_splits(cache, protocol, seed, cfg):
            if folds is not None and k not in folds:
                continue
            tag = f"seed{seed}_fold{k}"
            if os.path.exists(os.path.join(out, f"{tag}_metrics.json")):
                print(f"  {tag}: done already, skipping")
                continue
            if protocol == "disjoint":
                overlap = set(widx["subject"].values[te]) & set(widx["subject"].values[np.r_[tr, va]])
                assert not overlap, "subject leakage between train and test"
            t0 = time.time()
            print(f"[{exp_name} | {protocol}] {tag}: train {len(tr)}  inner-val {len(va)}  test {len(te)} windows")
            model, info = train_fold(exp, cache, tr, va, seed, cfg, verbose)
            prob = predict(model, cache, te, exp)

            wdf = pd.DataFrame({"seed": seed, "fold": k, "window": te,
                                "record": widx["record"].values[te],
                                "subject": widx["subject"].values[te],
                                "label": widx["label"].values[te], "prob": prob})
            rdf = (wdf.groupby(["seed", "fold", "record", "subject", "label"], as_index=False)
                      .agg(prob=("prob", "mean"), n_windows=("prob", "size")))
            m_win = binary_metrics(wdf["label"], wdf["prob"])
            m_rec = binary_metrics(rdf["label"], rdf["prob"])
            metrics = {"seed": seed, "fold": k, **info, "seconds": time.time() - t0,
                       "window": m_win, "record": m_rec}
            torch.save(model.state_dict(), os.path.join(out, f"{tag}.pt"))
            wdf.to_csv(os.path.join(out, f"{tag}_windows.csv.gz"), index=False)
            rdf.to_csv(os.path.join(out, f"{tag}_records.csv"), index=False)
            np.save(os.path.join(out, f"{tag}_split.npy"),
                    {"train": tr, "val": va, "test": te}, allow_pickle=True)
            save_json(metrics, os.path.join(out, f"{tag}_metrics.json"))
            print(f"  {tag}: record acc {m_rec['accuracy']:.4f}  window acc {m_win['accuracy']:.4f}  "
                  f"AUC {m_rec['auc']:.4f}  ({metrics['seconds']:.0f}s, best epoch {info['best_epoch']})")
    return summarize_run(out)


def summarize_run(run_dir: str) -> pd.DataFrame:
    import glob
    from common import load_json
    rows = []
    for f in sorted(glob.glob(os.path.join(run_dir, "*_metrics.json"))):
        m = load_json(f)
        for level in ("record", "window"):
            rows.append({"seed": m["seed"], "fold": m["fold"], "level": level,
                         **{k: v for k, v in m[level].items()}})
    df = pd.DataFrame(rows)
    if len(df):
        s = df.groupby("level")["accuracy"].agg(["mean", lambda v: v.std(ddof=0), "count"])
        s.columns = ["mean", "sd", "count"]
        print(f"\n{os.path.basename(run_dir)}\n{(s * [100, 100, 1]).round(2).to_string()}")
        df.to_csv(os.path.join(run_dir, "fold_metrics.csv"), index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--protocol", default="disjoint", choices=["disjoint", "segment_shuffled"])
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--out_root", default=None)
    a = ap.parse_args()
    if a.out_root:
        CFG.out_root = a.out_root
    run_experiment(a.exp, a.protocol, a.seeds)
