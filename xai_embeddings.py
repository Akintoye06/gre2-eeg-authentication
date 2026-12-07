"""
xai_embeddings.py — Step 4a: feature-space analysis for Comment 1.5 (Direction B).

Compares what EEGNet learns under the segment-shuffled protocol (test windows
come from recordings seen in training) and the subject-disjoint protocol.

For one fold of each protocol it:
  1. extracts the penultimate features of the test windows,
  2. projects them with UMAP and t-SNE,
  3. quantifies what the pictures show, so the claim does not rest on a plot:
       - silhouette score by recording, by subject and by class (cosine)
       - same-recording neighbour rate: share of windows whose nearest
         neighbour (excluding time-overlapping windows) is from the SAME
         recording -> how strongly recording-specific signatures are encoded
       - cross-recording subject re-identification: for subjects with 2+
         recordings, share of windows whose nearest neighbour from a DIFFERENT
         recording belongs to the same subject (the biometric property)
       - the same numbers for an untrained (random-weight) EEGNet as a floor

Outputs (CFG.results_dir / CFG.figures_dir):
  embedding_metrics.csv
  fig_embeddings_umap.(png|pdf), fig_embeddings_tsne.(png|pdf)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

from common import CFG, set_seed
from data_cache import WindowCache
from models import EXPERIMENTS, adapt_input, build_model
from train_cv import DEVICE, get_cache, run_name

# Reference palette (dataviz skill): categorical slots 1-3, neutral grey, ink.
SLOT = ["#2a78d6", "#eb6834", "#1baf7a"]
GREY = "#c9c8c2"
INK, INK2 = "#0b0b0b", "#52514e"


def load_fold(exp_name, protocol, seed, fold, cfg=CFG):
    d = os.path.join(cfg.runs_dir, run_name(exp_name, protocol))
    split = np.load(os.path.join(d, f"seed{seed}_fold{fold}_split.npy"), allow_pickle=True).item()
    exp = EXPERIMENTS[exp_name]
    model = build_model(exp).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(d, f"seed{seed}_fold{fold}.pt"), map_location=DEVICE))
    model.eval()
    return model, exp, split


@torch.no_grad()
def extract(model, cache: WindowCache, idx, exp, batch=512) -> np.ndarray:
    feats = []
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        x, k = adapt_input(cache.X(b, zscore=exp["zscore"]), exp, cache.sfreq)
        f = model.features(torch.from_numpy(x).to(DEVICE)).float().cpu().numpy()
        feats.append(f.reshape(len(b), k, -1).mean(1))
    return np.concatenate(feats)


def sample_windows(cache, test_idx, max_windows, seed):
    """Keep whole recordings (so neighbours can come from the same recording)."""
    rng = np.random.RandomState(seed)
    idx = cache.index.iloc[test_idx]
    recs = np.array(idx["record"].unique(), dtype=object)
    rng.shuffle(recs)
    per_rec = idx.groupby("record").size()
    keep, n = [], 0
    for r in recs:
        if n >= max_windows:
            break
        keep.append(r)
        n += per_rec[r]
    return np.asarray(test_idx)[idx["record"].isin(keep).values]


def neighbour_metrics(F, meta, win_samples, step_samples):
    """Nearest-neighbour rates described in the module docstring (cosine distance)."""
    from sklearn.preprocessing import normalize
    Z = normalize(F)
    S = Z @ Z.T
    rec = meta["record"].to_numpy(dtype=object)
    subj = meta["subject"].to_numpy(dtype=object)
    start = meta["start"].to_numpy(dtype=np.int64)
    same_rec = rec[:, None] == rec[None, :]
    overlap = same_rec & (np.abs(start[:, None] - start[None, :]) < win_samples)
    S1 = np.where(overlap, -np.inf, S)                       # exclude self + overlapping windows
    nn1 = S1.argmax(1)
    same_recording_rate = float((rec[nn1] == rec).mean())

    S2 = np.where(same_rec, -np.inf, S)                      # neighbours from OTHER recordings only
    multi = meta.groupby("subject")["record"].nunique()
    has_multi = meta["subject"].map(multi).values >= 2
    if has_multi.sum() > 0:
        nn2 = S2.argmax(1)
        reid = float((subj[nn2] == subj)[has_multi].mean())
        n_multi = int(meta.loc[has_multi, "subject"].nunique())
    else:
        reid, n_multi = float("nan"), 0
    return same_recording_rate, reid, n_multi


def silhouettes(F, meta):
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(F)
    out = {}
    for col in ("record", "subject", "label"):
        lab = meta[col].to_numpy(dtype=object).astype(str)
        out[f"silhouette_{col}"] = float(silhouette_score(Z, lab, metric="cosine")) \
            if 1 < len(np.unique(lab)) < len(lab) else float("nan")
    return out


def project(F, method, seed):
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(F)
    if method == "umap":
        import umap
        return umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=seed).fit_transform(Z)
    from sklearn.manifold import TSNE
    return TSNE(n_components=2, perplexity=min(30, max(2, (len(Z) - 1) // 3)), init="pca", learning_rate="auto",
                metric="cosine", random_state=seed).fit_transform(Z)


def run(exp_name="EEGNet_z", seed=0, fold=0, max_windows=3000, cfg=CFG,
        protocols=("segment_shuffled", "disjoint")):
    cache = get_cache(cfg)
    win = int(cfg.window_sec * cfg.sfreq)
    step = int(win * (1 - cfg.overlap))
    rows, panels = [], {}
    # Same windows for every protocol: the test windows of the subject-disjoint fold.
    # The segment-shuffled model has seen other windows of these recordings during
    # training; the subject-disjoint model has never seen these subjects. Any extra
    # clustering by recording under the shuffled model is therefore memorization.
    _, _, ref_split = load_fold(exp_name, "disjoint", seed, fold, cfg)
    idx = sample_windows(cache, ref_split["test"], max_windows, seed)
    meta = cache.index.iloc[idx].reset_index(drop=True)
    for protocol in protocols:
        model, exp, _ = load_fold(exp_name, protocol, seed, fold, cfg)
        for which, m in (("trained", model), ("untrained", None)):
            if m is None:
                set_seed(seed)
                m = build_model(exp).to(DEVICE).eval()
            F = extract(m, cache, idx, exp)
            same_rec, reid, n_multi = neighbour_metrics(F, meta, win, step)
            rows.append({"protocol": protocol, "weights": which, "n_windows": len(idx),
                         "n_records": meta["record"].nunique(), "n_subjects": meta["subject"].nunique(),
                         "n_multi_record_subjects": n_multi,
                         "same_recording_nn_rate": same_rec, "cross_recording_subject_reid": reid,
                         **silhouettes(F, meta)})
            if which == "trained":
                panels[protocol] = (F, meta)
        print(pd.DataFrame(rows).tail(2).round(3).to_string(index=False))
    res = pd.DataFrame(rows)
    os.makedirs(cfg.results_dir, exist_ok=True)
    res.to_csv(os.path.join(cfg.results_dir, "embedding_metrics.csv"), index=False)
    for method in ("umap", "tsne"):
        plot(panels, method, seed, os.path.join(cfg.figures_dir, f"fig_embeddings_{method}"), res)
    return res


def plot(panels, method, seed, path_stem, res):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    titles = {"segment_shuffled": "Segment-shuffled protocol", "disjoint": "Subject-disjoint protocol"}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6))
    for r, protocol in enumerate(p for p in ("segment_shuffled", "disjoint") if p in panels):
        F, meta = panels[protocol]
        E = project(F, method, seed)
        met = res[(res.protocol == protocol) & (res.weights == "trained")].iloc[0]
        # Left: three recordings highlighted, everything else grey
        ax = axes[r, 0]
        ax.scatter(E[:, 0], E[:, 1], s=4, c=GREY, linewidths=0, rasterized=True)
        top = meta["record"].value_counts().index[:3]
        for j, rec in enumerate(top):
            m = (meta["record"] == rec).values
            ax.scatter(E[m, 0], E[m, 1], s=10, c=SLOT[j], edgecolors="white", linewidths=0.4,
                       label=f"Recording {j + 1}")
        ax.set_title(f"{titles[protocol]}\nby recording  (same-recording NN {met.same_recording_nn_rate:.0%})",
                     fontsize=9, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=7, loc="best", markerscale=1.2)
        # Right: by class
        ax = axes[r, 1]
        for j, (lab, name) in enumerate(((0, "Normal"), (1, "Abnormal"))):
            m = (meta["label"] == lab).values
            ax.scatter(E[m, 0], E[m, 1], s=4, c=SLOT[j], linewidths=0, alpha=0.7, label=name, rasterized=True)
        ax.set_title(f"by class  (silhouette {met.silhouette_label:.2f})", fontsize=9, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=7, loc="best", markerscale=2)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"EEGNet feature space ({method.upper()}), identical windows: one subject-disjoint test fold", fontsize=10, color=INK)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path_stem), exist_ok=True)
    fig.savefig(path_stem + ".png", dpi=300)
    fig.savefig(path_stem + ".pdf")
    plt.close(fig)
    print(f"saved {path_stem}.png/.pdf")


if __name__ == "__main__":
    run()
