"""
report_figures.py — Step 3b: the tables and figures that replace the
single-split material (Comment 1.1) and the hand-entered security metrics.

All values come from the saved per-recording predictions (seed 0, the five
test folds pooled, so every recording is tested exactly once).

Outputs (CFG.results_dir / CFG.figures_dir):
  table_per_class.tex      per-class precision/recall/F1 + FAR/FRR, with vs without z-score
                           (replaces Tables 4, 5 and 6)
  fig_confusion.(png|pdf)  confusion matrix of EEGNet, pooled test folds (replaces Figure 1)
  fig_det.(png|pdf)        DET curves for every model from their scores (replaces Figure 7)
  security_metrics.csv     FAR, FRR, EER, AUC per model (replaces Table 7's security columns
                           and Figure 5)
"""
from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd

from common import CFG, binary_metrics
from stats import load_level

INK, INK2, GRID = "#0b0b0b", "#52514e", "#c9c8c2"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda52b", "#8f5ad8", "#d64b73", "#4ab5c4", "#7d7b74", "#2f4b7c"]


def pooled(run_dir: str) -> pd.DataFrame:
    df = load_level(run_dir, "record")
    return df[df["seed"] == df["seed"].min()]


def per_class(df: pd.DataFrame) -> Dict[str, float]:
    from sklearn.metrics import precision_recall_fscore_support
    y, pred = df["label"].values, (df["prob"].values >= 0.5).astype(int)
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    m = binary_metrics(y, df["prob"].values)
    return {"normal_p": p[0], "normal_r": r[0], "normal_f1": f[0], "n_normal": n[0],
            "abnormal_p": p[1], "abnormal_r": r[1], "abnormal_f1": f[1], "n_abnormal": n[1],
            "accuracy": m["accuracy"], "far": m["far"], "frr": m["frr"], "eer": m["eer"], "auc": m["auc"]}


def table_per_class(runs: Dict[str, str], path: str) -> pd.DataFrame:
    rows = {name: per_class(pooled(d)) for name, d in runs.items()}
    t = pd.DataFrame(rows)
    labels = [("accuracy", "Overall accuracy"), ("normal_p", "Normal precision"), ("normal_r", "Normal recall"),
              ("normal_f1", "Normal F1"), ("abnormal_p", "Abnormal precision"), ("abnormal_r", "Abnormal recall"),
              ("abnormal_f1", "Abnormal F1"), ("far", "FAR"), ("frr", "FRR"), ("eer", "EER"), ("auc", "AUC")]
    cols = list(runs)
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Per-class performance of EEGNet with and without per-channel z-score "
             r"normalization (recording level; five subject-disjoint test folds pooled, "
             f"{int(t.loc['n_normal', cols[0]] + t.loc['n_abnormal', cols[0]])} recordings).}}",
             r"\label{tab:perclass}", r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\hline",
             "Metric & " + " & ".join(c.replace("_", " ") for c in cols) + r" \\", r"\hline"]
    for key, lab in labels:
        pct = key in ("accuracy", "far", "frr", "eer")
        vals = [f"{100 * t.loc[key, c]:.2f}\\%" if pct else f"{t.loc[key, c]:.3f}" for c in cols]
        lines.append(f"{lab} & " + " & ".join(vals) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return t


def fig_confusion(run_dir: str, path_stem: str, title: str = "EEGNet, pooled test folds"):
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    df = pooled(run_dir)
    cm = confusion_matrix(df["label"], (df["prob"] >= 0.5).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.0, 3.4))
    ax.imshow(cm, cmap="Blues")
    names = ["Normal", "Abnormal"]
    tags = [["TN", "FP\nfalse rejection"], ["FN\nfalse acceptance", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{tags[i][j]}", ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(names, fontsize=8)
    ax.set_yticks([0, 1]); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Predicted", fontsize=8, color=INK2); ax.set_ylabel("Actual", fontsize=8, color=INK2)
    ax.set_title(f"{title} (n = {cm.sum()})", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path_stem + ".png", dpi=300); fig.savefig(path_stem + ".pdf")
    plt.close(fig)
    return cm


DISPLAY = {"EEGNet_z": "EEGNet (ours)", "EEGNet": "EEGNet (ours)", "EEGNet_noz": "EEGNet w/o z-score",
           "Hybrid": "Hybrid fusion (ours)", "Yu2019": "Yu et al. (2019)", "Wang2020": "Wang et al. (2020)",
           "Yap2023": "Yap et al. (2023)", "Stergiadis2022": "Stergiadis et al. (2022)",
           "Alsumari2023": "Alsumari et al. (2023)"}


def fig_det(runs: Dict[str, str], path_stem: str):
    """Real DET curves: FRR vs FAR over every threshold, on probit axes."""
    import matplotlib.pyplot as plt
    from scipy.stats import norm
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ticks = np.array([0.02, 0.05, 0.1, 0.2, 0.4, 0.6])
    rows = []
    for j, (name, d) in enumerate(runs.items()):
        df = pooled(d)
        fpr, tpr, _ = roc_curve(df["label"], df["prob"])     # positive = abnormal
        far, frr = 1 - tpr, fpr                              # paper convention (see common.binary_metrics)
        keep = (far > 0) & (frr > 0) & (far < 1) & (frr < 1)
        m = binary_metrics(df["label"].values, df["prob"].values)
        ax.plot(norm.ppf(far[keep]), norm.ppf(frr[keep]), color=SLOT[j % len(SLOT)], lw=1.5,
                label=f"{DISPLAY.get(name, name.replace('_', ' '))} (EER {100 * m['eer']:.1f}%)")
        rows.append({"model": name, "eer": m["eer"], "auc": m["auc"], "far": m["far"], "frr": m["frr"]})
    lim = norm.ppf([0.01, 0.7])
    ax.plot(lim, lim, color=GRID, lw=1, ls="--")
    ax.set_xticks(norm.ppf(ticks)); ax.set_xticklabels([f"{int(100 * t)}" for t in ticks])
    ax.set_yticks(norm.ppf(ticks)); ax.set_yticklabels([f"{int(100 * t)}" for t in ticks])
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xlabel("False acceptance rate, FAR (%)", fontsize=9, color=INK2)
    ax.set_ylabel("False rejection rate, FRR (%)", fontsize=9, color=INK2)
    ax.grid(color=GRID, lw=0.5, alpha=0.6)
    h, l = ax.get_legend_handles_labels()                    # legend ordered best → worst EER
    order = np.argsort([r["eer"] for r in rows])
    ax.legend([h[i] for i in order], [l[i] for i in order], fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path_stem + ".png", dpi=300); fig.savefig(path_stem + ".pdf")
    plt.close(fig)
    return pd.DataFrame(rows)


def run(zscore_runs: Dict[str, str], all_runs: Dict[str, str], cfg=CFG):
    """
    zscore_runs: {'With z-score': runs/EEGNet_z__disjoint, 'Without z-score': runs/EEGNet_noz__disjoint}
    all_runs:    every model for the DET figure / security table
    """
    os.makedirs(cfg.results_dir, exist_ok=True); os.makedirs(cfg.figures_dir, exist_ok=True)
    t = table_per_class(zscore_runs, os.path.join(cfg.results_dir, "table_per_class.tex"))
    cm = fig_confusion(list(zscore_runs.values())[0], os.path.join(cfg.figures_dir, "fig_confusion"))
    sec = fig_det(all_runs, os.path.join(cfg.figures_dir, "fig_det"))
    sec.to_csv(os.path.join(cfg.results_dir, "security_metrics.csv"), index=False)
    print("Per-class (pooled test folds):\n", t.drop(["n_normal", "n_abnormal"]).round(4).to_string())
    print("\nConfusion matrix [[TN, FP], [FN, TP]]:\n", cm)
    print("\nSecurity metrics (%):\n", (sec.set_index("model")[["far", "frr", "eer"]] * 100).round(2)
          .join(sec.set_index("model")["auc"].round(3)).to_string())
    return t, cm, sec


def operating_points(runs: Dict[str, str], targets=(0.05, 0.10), path: str = None) -> pd.DataFrame:
    """
    Stakeholder operating points from per-recording scores (seed 0, pooled test folds).
      security-first  (network administrator): lowest FRR with FAR <= target
      usability-first (legitimate user):       lowest FAR with FRR <= target
    FAR = 1 - abnormal recall, FRR = 1 - normal recall (paper convention).
    """
    from sklearn.metrics import roc_curve
    rows = []
    for name, d in runs.items():
        df = pooled(d)
        fpr, tpr, _ = roc_curve(df["label"], df["prob"])
        far, frr = 1 - tpr, fpr
        row = {"model": DISPLAY.get(name, name)}
        for t in targets:
            ok = far <= t
            row[f"FRR@FAR<={int(100 * t)}%"] = 100 * float(frr[ok].min()) if ok.any() else np.nan
            ok = frr <= t
            row[f"FAR@FRR<={int(100 * t)}%"] = 100 * float(far[ok].min()) if ok.any() else np.nan
        rows.append(row)
    out = pd.DataFrame(rows).set_index("model")
    if path:
        out.round(2).to_csv(path)
    return out
