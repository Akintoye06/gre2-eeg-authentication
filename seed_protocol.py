"""
seed_protocol.py — Step 2b: SEED protocol contrast with saved predictions.

Re-runs the notebook-04 experiment (DE features, de_LDS, 62 ch x 5 bands, MLP)
under two protocols, over 3 seeds, saving per-window predictions so the
SEED numbers get the same CIs and tests as TUABEXB (Comments 1.3 and 1.4):

  subject_dependent : each subject's own data in train and test
                      (per subject-session: first 9 film clips train,
                      last 6 test -- the standard SEED protocol). CHECK that
                      this matches the Wang et al. (2020) protocol as you
                      describe it in Section 4.5.2; edit split_subject_dependent()
                      if their split differs.
  disjoint          : 5-fold subject-disjoint CV (as in notebook 04)

Fix versus notebook 04: z-score statistics are fit on the training fold only.

Outputs: CFG.runs_dir/SEED_MLP__<protocol>/fold_metrics.csv and *_windows.csv.gz
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn as nn

from common import CFG, save_json, set_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_seed_features(features_dir=None, cfg=CFG):
    features_dir = features_dir or cfg.seed_features_dir
    X, y, subj, sess, clip = [], [], [], [], []
    files = sorted(f for f in os.listdir(features_dir) if f.endswith(".mat") and f[0].isdigit())
    label_map = {-1: 0, 0: 1, 1: 2}
    labels_file = os.path.join(features_dir, "label.mat")
    global_labels = sio.loadmat(labels_file)["label"].flatten() if os.path.exists(labels_file) else None
    sess_counter = {}
    for f in files:
        s_id = int(f.split("_")[0]) - 1
        sess_counter[s_id] = sess_counter.get(s_id, 0) + 1
        mat = sio.loadmat(os.path.join(features_dir, f))
        keys = sorted((k for k in mat if k.startswith("de_LDS")), key=lambda k: int(k.replace("de_LDS", "")))
        labs = mat["label"].flatten() if "label" in mat else global_labels
        for ci, k in enumerate(keys):
            de = mat[k]                                   # (62, n_windows, 5) in SEED
            if de.shape[0] == 62:
                de = de.transpose(1, 0, 2)                # -> (n_windows, 62, 5)
            n = de.shape[0]
            X.append(de.reshape(n, -1)); y += [label_map[int(labs[ci])]] * n
            subj += [s_id] * n; sess += [sess_counter[s_id]] * n; clip += [ci] * n
    meta = pd.DataFrame({"subject": subj, "session": sess, "clip": clip, "label": y})
    meta["record"] = meta["subject"].astype(str) + "_s" + meta["session"].astype(str) + "_c" + meta["clip"].astype(str)
    return np.vstack(X).astype(np.float32), meta


class MLP(nn.Module):
    def __init__(self, d, n_classes=3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(128, n_classes))

    def forward(self, x):
        return self.net(x)


def split_subject_dependent(meta):
    tr = np.where(meta["clip"].values < 9)[0]
    te = np.where(meta["clip"].values >= 9)[0]
    yield 0, tr, te


def split_disjoint(meta, seed, n_folds=5):
    subs = np.array(sorted(meta["subject"].unique()))
    rng = np.random.RandomState(seed)
    if seed != 0:
        rng.shuffle(subs)
    fold_of = {s: i % n_folds for i, s in enumerate(subs)}
    f = meta["subject"].map(fold_of).values
    for k in range(n_folds):
        yield k, np.where(f != k)[0], np.where(f == k)[0]


def train_eval(X, y, tr, te, seed, epochs=50):
    set_seed(seed)
    X = np.asarray(X, dtype=np.float32)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8          # train-fold statistics only
    Xtr = torch.from_numpy((X[tr] - mu) / sd); ytr = torch.from_numpy(y[tr]).long()
    Xte = torch.from_numpy((X[te] - mu) / sd)
    model = MLP(X.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(tr), generator=g).split(256):
            opt.zero_grad(); crit(model(Xtr[b].to(DEVICE)), ytr[b].to(DEVICE)).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return model(Xte.to(DEVICE)).argmax(1).cpu().numpy()


def run(protocols=("subject_dependent", "disjoint"), seeds=None, cfg=CFG, X=None, meta=None):
    seeds = cfg.seeds if seeds is None else seeds
    if X is None:
        X, meta = load_seed_features(cfg=cfg)
    y = meta["label"].values
    out_rows = []
    for protocol in protocols:
        out = os.path.join(cfg.runs_dir, f"SEED_MLP__{protocol}")
        os.makedirs(out, exist_ok=True)
        for seed in seeds:
            splits = split_subject_dependent(meta) if protocol == "subject_dependent" else split_disjoint(meta, seed)
            for k, tr, te in splits:
                pred = train_eval(X, y, tr, te, seed)
                acc = float((pred == y[te]).mean())
                wdf = meta.iloc[te][["subject", "record", "label"]].assign(seed=seed, fold=k, pred=pred)
                wdf["correct"] = (wdf["pred"] == wdf["label"]).astype(int)
                wdf.to_csv(os.path.join(out, f"seed{seed}_fold{k}_windows.csv.gz"), index=False)
                out_rows.append({"protocol": protocol, "seed": seed, "fold": k, "accuracy": acc, "n": len(te)})
                print(f"  SEED {protocol} seed {seed} fold {k}: {100 * acc:.2f}%")
        pd.DataFrame([r for r in out_rows if r["protocol"] == protocol]).to_csv(
            os.path.join(out, "fold_metrics.csv"), index=False)
    res = pd.DataFrame(out_rows)
    summ = res.groupby("protocol")["accuracy"].agg(["mean", "std", "count"]) * [100, 100, 1]
    print(summ.round(2).to_string())
    save_json({p: {"mean": float(r["mean"]), "sd": float(r["std"])} for p, r in summ.iterrows()},
              os.path.join(cfg.results_dir, "seed_protocol_summary.json"))
    return res


if __name__ == "__main__":
    run()
