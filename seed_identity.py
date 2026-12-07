"""
seed_identity.py — Step 2c: SEED *identity* recognition (closed set, 15 subjects).

Why: Wang et al. (2020) report 99.7% for identifying WHO the person is. Step 2b
classifies EMOTION, so it cannot be compared with that number. This script runs
the like-for-like task (15-class subject identification) on the same DE features
and the same MLP, under three protocols of increasing strictness:

  random_window  5-fold CV over windows pooled from all subjects, sessions and
                 clips (windows of the same clip land in train and test).
                 Closest to a random-split evaluation. NOTE: de_LDS features are
                 smoothed across neighbouring windows, so this split leaks.
  cross_clip     Within each session, clips 1-9 train, clips 10-15 test
                 (same day and cap placement, different film / emotion).
  cross_session  Leave-one-session-out: train on two recording days, test on
                 the third (3 folds). The authentication-relevant protocol:
                 the person is enrolled on one day and verified on another.

Subject-disjoint testing is impossible for closed-set identification (a model
cannot name a person it has never seen), so cross_session is the strict protocol.

Same MLP, optimiser and fixed 50-epoch budget as seed_protocol.py; z-score
statistics fit on the training split only. Reports window-level accuracy and
trial-level accuracy (mean softmax over each clip's windows). Chance = 1/15.

Outputs:
  runs_dir/SEED_ID__<protocol>/seed<s>_fold<k>_windows.csv.gz, fold_metrics.csv
  results_dir/seed_identity_summary.json, seed_identity_table.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import CFG, save_json, set_seed
from seed_protocol import MLP, load_seed_features

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROTOCOLS = ("random_window", "cross_clip", "cross_session")


# ---------------------------------------------------------------- splits
def split_random_window(meta, seed, n_folds=5):
    rng = np.random.RandomState(seed)
    f = rng.permutation(len(meta)) % n_folds
    for k in range(n_folds):
        yield k, np.where(f != k)[0], np.where(f == k)[0]


def split_cross_clip(meta, seed):
    c = meta["clip"].values
    yield 0, np.where(c < 9)[0], np.where(c >= 9)[0]


def split_cross_session(meta, seed):
    s = meta["session"].values
    for k, test_sess in enumerate(sorted(np.unique(s))):
        yield k, np.where(s != test_sess)[0], np.where(s == test_sess)[0]


SPLITS = {"random_window": split_random_window, "cross_clip": split_cross_clip,
          "cross_session": split_cross_session}


# ---------------------------------------------------------------- training
def train_predict(X, y, tr, te, seed, n_classes, epochs=50, bs=256):
    set_seed(seed)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Xtr = torch.from_numpy((X[tr] - mu) / sd).to(DEVICE)
    ytr = torch.from_numpy(y[tr]).long().to(DEVICE)
    Xte = torch.from_numpy((X[te] - mu) / sd).to(DEVICE)
    model = MLP(X.shape[1], n_classes).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(tr), generator=g).split(bs):
            b = b.to(DEVICE)
            opt.zero_grad(); crit(model(Xtr[b]), ytr[b]).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(Xte), 1).cpu().numpy()


def trial_accuracy(wdf, prob):
    """Mean softmax over each clip's test windows, then argmax."""
    P = pd.DataFrame(prob, index=wdf.index)
    P["record"] = wdf["record"].values
    mean_p = P.groupby("record").mean()
    true = wdf.groupby("record")["subject"].first().loc[mean_p.index].values
    return float((mean_p.values.argmax(1) == true).mean()), len(true)


# ---------------------------------------------------------------- statistics
def paired_window_diff(a, b, n_boot=10000, seed=0):
    """
    a, b: window DataFrames (columns idx, seed, correct) for two protocols that
    test every window once per seed (random_window and cross_session).
    Paired bootstrap over clips (records), so correlated windows move together.
    """
    m = a.merge(b, on=["idx", "seed"], suffixes=("_a", "_b"))
    m["d"] = m["correct_a"] - m["correct_b"]
    per_rec = m.groupby("record_a")["d"].agg(["sum", "count"])
    s, n = per_rec["sum"].values, per_rec["count"].values
    rng = np.random.RandomState(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.randint(0, len(s), len(s))
        boots[i] = s[j].sum() / n[j].sum()
    return 100 * m["d"].mean(), 100 * np.percentile(boots, 2.5), 100 * np.percentile(boots, 97.5)


# ---------------------------------------------------------------- main
def run(protocols=PROTOCOLS, seeds=None, cfg=CFG, X=None, meta=None, epochs=50):
    seeds = cfg.seeds if seeds is None else seeds
    if X is None:
        X, meta = load_seed_features(cfg=cfg)
    X = np.asarray(X, dtype=np.float32)
    meta = meta.reset_index(drop=True)
    y = meta["subject"].values.astype(int)           # identity labels 0..14
    n_classes = int(y.max()) + 1
    print(f"SEED identity: {len(y):,} windows, {n_classes} subjects, "
          f"{meta['session'].nunique()} sessions, {meta['clip'].nunique()} clips per session")

    rows, windows = [], {}
    for protocol in protocols:
        out = os.path.join(cfg.runs_dir, f"SEED_ID__{protocol}")
        os.makedirs(out, exist_ok=True)
        wlist = []
        for seed in seeds:
            for k, tr, te in SPLITS[protocol](meta, seed):
                prob = train_predict(X, y, tr, te, seed, n_classes, epochs=epochs)
                wdf = meta.iloc[te][["subject", "session", "clip", "record"]].copy()
                wdf["idx"] = te; wdf["seed"] = seed; wdf["fold"] = k
                wdf["pred"] = prob.argmax(1)
                wdf["correct"] = (wdf["pred"] == wdf["subject"]).astype(int)
                w_acc = float(wdf["correct"].mean())
                t_acc, n_trials = trial_accuracy(wdf, prob)
                wdf.to_csv(os.path.join(out, f"seed{seed}_fold{k}_windows.csv.gz"), index=False)
                wlist.append(wdf)
                rows.append({"protocol": protocol, "seed": seed, "fold": k, "window_acc": w_acc,
                             "trial_acc": t_acc, "n_windows": len(te), "n_trials": n_trials})
                print(f"  {protocol:14s} seed {seed} fold {k}: window {100 * w_acc:6.2f}%  "
                      f"trial {100 * t_acc:6.2f}%  ({n_trials} trials)")
        pd.DataFrame([r for r in rows if r["protocol"] == protocol]).to_csv(
            os.path.join(out, "fold_metrics.csv"), index=False)
        windows[protocol] = pd.concat(wlist, ignore_index=True)

    res = pd.DataFrame(rows)
    summ = {}
    for p, g in res.groupby("protocol", sort=False):
        summ[p] = {"window_mean": 100 * g["window_acc"].mean(), "window_sd": 100 * g["window_acc"].std(ddof=0),
                   "trial_mean": 100 * g["trial_acc"].mean(), "trial_sd": 100 * g["trial_acc"].std(ddof=0),
                   "n_folds": int(len(g))}
    summ["chance"] = 100.0 / n_classes

    if {"random_window", "cross_session"} <= set(windows):
        d, lo, hi = paired_window_diff(windows["random_window"], windows["cross_session"])
        summ["random_minus_cross_session_pp"] = {"diff": d, "ci_low": lo, "ci_high": hi}
        print(f"\nrandom_window − cross_session (window level): {d:+.2f} pp, 95% CI [{lo:+.2f}, {hi:+.2f}]")

    table = pd.DataFrame({p: v for p, v in summ.items() if isinstance(v, dict) and "window_mean" in v}).T
    print("\nSEED identity (15 subjects, chance 6.67%):\n", table.round(2).to_string())
    os.makedirs(cfg.results_dir, exist_ok=True)
    table.to_csv(os.path.join(cfg.results_dir, "seed_identity_table.csv"))
    save_json(summ, os.path.join(cfg.results_dir, "seed_identity_summary.json"))
    return res, summ


if __name__ == "__main__":
    run()
