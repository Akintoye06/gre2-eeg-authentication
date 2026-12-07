"""
xai_attribution.py — Step 4b: channel and frequency importance for Comment 1.5.

Three complementary analyses on the trained EEGNet (all 5 folds of seed 0):

  1. Integrated Gradients (Captum): |attribution| summed over time per channel,
     normalised per window, averaged over correctly classified test windows.
     Reported per channel (topographic map) and per scalp region.
  2. Region occlusion: zero one scalp region and measure the drop in recording-
     level accuracy and AUC. A model-agnostic check on the IG ranking.
  3. Band occlusion: remove one frequency band (FFT band-stop) and measure the
     drop. This answers "which bands drive decisions" without relying on
     gradients, which are hard to read in the frequency domain.

Run for both protocols to show how the shuffled-split model's evidence differs.

Outputs:
  attribution_channels.csv, attribution_regions.csv, occlusion.csv
  fig_topomap_ig.(png|pdf), fig_occlusion.(png|pdf)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

from common import BANDS, CFG, CHANNELS_1020, REGIONS, binary_metrics, mne_channel_name
from models import adapt_input
from train_cv import DEVICE, get_cache
from xai_embeddings import GREY, INK, INK2, SLOT, load_fold


# ---------------------------------------------------------------------------
# 1. Integrated Gradients
# ---------------------------------------------------------------------------
def integrated_gradients(model, x: np.ndarray, target: np.ndarray, n_steps=50, batch=64):
    from captum.attr import IntegratedGradients
    ig = IntegratedGradients(model)
    out = []
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(x[s:s + batch]).to(DEVICE).requires_grad_(True)
        tb = torch.from_numpy(target[s:s + batch]).long().to(DEVICE)
        a = ig.attribute(xb, baselines=torch.zeros_like(xb), target=tb, n_steps=n_steps,
                         internal_batch_size=batch)
        out.append(a.detach().abs().sum(-1).cpu().numpy())   # [B, C]
    A = np.concatenate(out)
    return A / (A.sum(1, keepdims=True) + 1e-12)


def channel_importance(exp_name="EEGNet_z", protocol="disjoint", seed=0, folds=range(5),
                       max_windows_per_fold=1000, cfg=CFG):
    cache = get_cache(cfg)
    rng = np.random.RandomState(seed)
    per_fold = []
    for k in folds:
        model, exp, split = load_fold(exp_name, protocol, seed, k, cfg)
        if exp.get("channels") is not None or exp["window_sec"] != cfg.window_sec:
            raise ValueError("Attribution expects the 21-channel, 5 s EEGNet runs.")
        te = np.asarray(split["test"])
        te = te[rng.permutation(len(te))[:max_windows_per_fold]]
        x = cache.X(te, zscore=exp["zscore"])
        y = cache.index["label"].values[te]
        with torch.no_grad():
            pred = model(torch.from_numpy(x).to(DEVICE)).argmax(1).cpu().numpy()
        ok = pred == y                                       # explain correct decisions
        A = integrated_gradients(model, x[ok], y[ok])
        for lab in (0, 1):
            m = y[ok] == lab
            per_fold.append(pd.DataFrame({"protocol": protocol, "fold": k, "class": lab,
                                          "channel": CHANNELS_1020, "importance": A[m].mean(0)}))
    ch = pd.concat(per_fold)
    reg_rows = []
    for (fold, lab), g in ch.groupby(["fold", "class"]):
        imp = dict(zip(g["channel"], g["importance"]))
        for r, chans in REGIONS.items():
            share = sum(imp[c] for c in chans)
            reg_rows.append({"protocol": protocol, "fold": fold, "class": lab, "region": r,
                             "share": share, "per_channel": share / len(chans)})
    return ch, pd.DataFrame(reg_rows)


# ---------------------------------------------------------------------------
# 2 + 3. Occlusion (region and band)
# ---------------------------------------------------------------------------
def bandstop(x: np.ndarray, lo: float, hi: float, sfreq: int) -> np.ndarray:
    X = np.fft.rfft(x, axis=-1)
    f = np.fft.rfftfreq(x.shape[-1], 1 / sfreq)
    X[..., (f >= lo) & (f < hi)] = 0
    return np.fft.irfft(X, n=x.shape[-1], axis=-1).astype(np.float32)


@torch.no_grad()
def record_metrics(model, cache, idx, x, exp):
    probs = []
    for s in range(0, len(x), 512):
        xb, k = adapt_input(x[s:s + 512], exp, cache.sfreq)
        p = torch.softmax(model(torch.from_numpy(xb).to(DEVICE)).float(), 1)[:, 1].cpu().numpy()
        probs.append(p.reshape(-1, k).mean(1))
    df = pd.DataFrame({"record": cache.index["record"].values[idx],
                       "label": cache.index["label"].values[idx], "prob": np.concatenate(probs)})
    r = df.groupby(["record", "label"], as_index=False)["prob"].mean()
    m = binary_metrics(r["label"], r["prob"])
    return m["accuracy"], m["auc"]


def occlusion(exp_name="EEGNet_z", protocol="disjoint", seed=0, folds=range(5), cfg=CFG):
    cache = get_cache(cfg)
    rows = []
    for k in folds:
        model, exp, split = load_fold(exp_name, protocol, seed, k, cfg)
        te = np.asarray(split["test"])
        x = cache.X(te, zscore=exp["zscore"])
        acc0, auc0 = record_metrics(model, cache, te, x, exp)
        for r, chans in REGIONS.items():
            xo = x.copy()
            xo[:, [CHANNELS_1020.index(c) for c in chans], :] = 0
            acc, auc = record_metrics(model, cache, te, xo, exp)
            rows.append({"protocol": protocol, "fold": k, "kind": "region", "occluded": r,
                         "acc_drop_pp": 100 * (acc0 - acc), "auc_drop": auc0 - auc})
        for b, (lo, hi) in BANDS.items():
            acc, auc = record_metrics(model, cache, te, bandstop(x, lo, hi, cache.sfreq), exp)
            rows.append({"protocol": protocol, "fold": k, "kind": "band", "occluded": b,
                         "acc_drop_pp": 100 * (acc0 - acc), "auc_drop": auc0 - auc})
        print(f"  {protocol} fold {k}: baseline record acc {acc0:.4f}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_topomaps(ch: pd.DataFrame, path_stem: str):
    import matplotlib.pyplot as plt
    import mne
    names = [mne_channel_name(c) for c in CHANNELS_1020]
    info = mne.create_info(names, sfreq=100, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"), on_missing="ignore")
    has_pos = [i for i, c in enumerate(info["chs"]) if np.isfinite(c["loc"][:3]).all() and np.any(c["loc"][:3])]
    protocols = [p for p in ("segment_shuffled", "disjoint") if p in ch["protocol"].unique()]
    vals = {p: ch[ch.protocol == p].groupby("channel")["importance"].mean().reindex(CHANNELS_1020).values
            for p in protocols}
    vmax = max(v[has_pos].max() for v in vals.values())
    fig, axes = plt.subplots(1, len(protocols), figsize=(3.4 * len(protocols), 3.4))
    axes = np.atleast_1d(axes)
    titles = {"segment_shuffled": "Segment-shuffled", "disjoint": "Subject-disjoint"}
    sub = mne.pick_info(info, has_pos)
    for ax, p in zip(axes, protocols):
        im, _ = mne.viz.plot_topomap(vals[p][has_pos], sub, axes=ax, show=False, cmap="Blues",
                                     vlim=(0, vmax), contours=0, sensors=True, names=[names[i] for i in has_pos])
        ax.set_title(titles[p], fontsize=9, color=INK)
    cb = fig.colorbar(im, ax=list(axes), shrink=0.7)
    cb.set_label("Share of |Integrated Gradients|", color=INK2, fontsize=8)
    fig.savefig(path_stem + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(path_stem + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path_stem}.png/.pdf")


def plot_occlusion(occ: pd.DataFrame, path_stem: str):
    import matplotlib.pyplot as plt
    protocols = [p for p in ("disjoint", "segment_shuffled") if p in occ["protocol"].unique()]
    names = {"disjoint": "Subject-disjoint", "segment_shuffled": "Segment-shuffled"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=False)
    for ax, kind, title in ((axes[0], "band", "Frequency band removed"), (axes[1], "region", "Scalp region removed")):
        d = occ[occ.kind == kind]
        order = list(dict.fromkeys(d["occluded"]))
        x = np.arange(len(order))
        w = 0.8 / len(protocols)
        for j, p in enumerate(protocols):
            g = d[d.protocol == p].groupby("occluded")["acc_drop_pp"].agg(["mean", "std"]).reindex(order)
            ax.bar(x + (j - (len(protocols) - 1) / 2) * w, g["mean"], w * 0.92, yerr=g["std"],
                   color=SLOT[j], label=names[p], error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([o.split(" (")[0] for o in order], fontsize=8, rotation=0)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Accuracy drop (pp), mean ± SD over folds", fontsize=8, color=INK2)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path_stem + ".png", dpi=300)
    fig.savefig(path_stem + ".pdf")
    plt.close(fig)
    print(f"saved {path_stem}.png/.pdf")


def run(exp_name="EEGNet_z", seed=0, folds=range(5), protocols=("disjoint", "segment_shuffled"), cfg=CFG):
    chans, regs, occs = [], [], []
    for p in protocols:
        c, r = channel_importance(exp_name, p, seed, folds, cfg=cfg)
        chans.append(c); regs.append(r)
        occs.append(occlusion(exp_name, p, seed, folds, cfg))
    ch, rg, oc = pd.concat(chans), pd.concat(regs), pd.concat(occs)
    os.makedirs(cfg.results_dir, exist_ok=True)
    ch.to_csv(os.path.join(cfg.results_dir, "attribution_channels.csv"), index=False)
    rg.to_csv(os.path.join(cfg.results_dir, "attribution_regions.csv"), index=False)
    oc.to_csv(os.path.join(cfg.results_dir, "occlusion.csv"), index=False)
    os.makedirs(cfg.figures_dir, exist_ok=True)
    plot_topomaps(ch, os.path.join(cfg.figures_dir, "fig_topomap_ig"))
    plot_occlusion(oc, os.path.join(cfg.figures_dir, "fig_occlusion"))
    print(rg.groupby(["protocol", "region"])["share"].agg(["mean", "std"]).round(3).to_string())
    print(oc.groupby(["protocol", "kind", "occluded"])["acc_drop_pp"].agg(["mean", "std"]).round(2).to_string())
    return ch, rg, oc


if __name__ == "__main__":
    run()
