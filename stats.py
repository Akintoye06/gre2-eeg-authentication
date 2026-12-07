"""
stats.py — Step 3: statistical analysis for Comment 1.3 (and numbers for 1.1/1.4).

For every model:
  * 5-fold mean +/- SD on seed 0 (the headline number, same split as submission)
  * 3x5 repeated-CV mean +/- SD
  * pooled recording-level accuracy with a subject-clustered bootstrap 95% CI

For every paired comparison (same folds, so every test is paired):
  * exact McNemar test on per-recording correctness (seed 0, each recording once)
  * accuracy difference with a paired subject-clustered bootstrap 95% CI
  * paired t-test, Wilcoxon signed-rank and the Nadeau-Bengio corrected
    resampled t-test over the 15 (seed, fold) accuracies
  * Holm-Bonferroni correction within each family of comparisons

Why not only a 5-fold Wilcoxon: with 5 pairs its smallest possible two-sided
p-value is 2/32 = 0.0625, so it can never reach 0.05. With 15 pairs it can.

Outputs (CFG.results_dir):
  model_summary.csv, pairwise_tests.csv, protocol_contrast.csv,
  table_stats.tex (Table 8), results_macros.tex (every number the paper quotes)
"""
from __future__ import annotations

import glob
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats as st

from common import CFG, binary_metrics

N_BOOT = 10_000


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_level(run_dir: str, level: str = "record") -> pd.DataFrame:
    pat = "*_records.csv" if level == "record" else "*_windows.csv.gz"
    files = sorted(glob.glob(os.path.join(run_dir, pat)))
    if not files:
        raise FileNotFoundError(f"No {level} predictions in {run_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["correct"] = ((df["prob"] >= 0.5).astype(int) == df["label"]).astype(int)
    return df


def fold_acc(df: pd.DataFrame) -> pd.Series:
    return df.groupby(["seed", "fold"])["correct"].mean()


# ---------------------------------------------------------------------------
# Bootstrap (resampling SUBJECTS, because some subjects have several recordings)
# ---------------------------------------------------------------------------
def _subject_sums(df: pd.DataFrame, cols: List[str]):
    g = df.groupby("subject")
    return g.size().values.astype(float), [g[c].sum().values.astype(float) for c in cols]


def cluster_bootstrap_ci(df: pd.DataFrame, col: str = "correct", n_boot=N_BOOT, seed=0):
    n, (s,) = _subject_sums(df, [col])
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(n), size=(n_boot, len(n)))
    est = s[idx].sum(1) / n[idx].sum(1)
    return float(s.sum() / n.sum()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def paired_cluster_bootstrap(merged: pd.DataFrame, n_boot=N_BOOT, seed=0):
    merged = merged.assign(diff=merged["correct_a"] - merged["correct_b"])
    return cluster_bootstrap_ci(merged, "diff", n_boot, seed)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def mcnemar_exact(ca: np.ndarray, cb: np.ndarray):
    b = int(((ca == 1) & (cb == 0)).sum())
    c = int(((ca == 0) & (cb == 1)).sum())
    p = 1.0 if b + c == 0 else st.binomtest(b, b + c, 0.5).pvalue
    return b, c, float(p)


def nadeau_bengio(d: np.ndarray, test_train_ratio: float):
    """Corrected resampled t-test (Nadeau & Bengio, 2003) for repeated CV."""
    J = len(d)
    if J < 2 or np.var(d, ddof=1) == 0:
        return float("nan"), float("nan")
    t = d.mean() / np.sqrt((1 / J + test_train_ratio) * np.var(d, ddof=1))
    return float(t), float(2 * st.t.sf(abs(t), J - 1))


def holm(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def compare(name_a: str, df_a: pd.DataFrame, name_b: str, df_b: pd.DataFrame,
            n_folds: int = 5) -> Dict:
    keys = ["seed", "fold", "record"]
    m = df_a[keys + ["subject", "correct"]].merge(
        df_b[keys + ["correct"]], on=keys, suffixes=("_a", "_b"))
    if len(m) < 0.95 * min(len(df_a), len(df_b)):
        raise ValueError(f"{name_a} vs {name_b}: folds do not line up "
                         f"({len(m)} matched of {len(df_a)}/{len(df_b)}). Same protocol and seeds?")
    s0 = m[m["seed"] == m["seed"].min()]
    b, c, p_mc = mcnemar_exact(s0["correct_a"].values, s0["correct_b"].values)
    d_hat, d_lo, d_hi = paired_cluster_bootstrap(s0)

    fa = m.groupby(["seed", "fold"])["correct_a"].mean()
    fb = m.groupby(["seed", "fold"])["correct_b"].mean()
    d = (fa - fb).values
    t_p = st.ttest_rel(fa.values, fb.values).pvalue if len(d) > 1 else np.nan
    try:
        w_p = st.wilcoxon(fa.values, fb.values).pvalue if len(d) > 1 and np.any(d != 0) else np.nan
    except ValueError:
        w_p = np.nan
    _, nb_p = nadeau_bengio(d, 1 / (n_folds - 1))
    return {"A": name_a, "B": name_b,
            "acc_A": s0["correct_a"].mean(), "acc_B": s0["correct_b"].mean(),
            "delta_pp": 100 * d_hat, "delta_ci_lo_pp": 100 * d_lo, "delta_ci_hi_pp": 100 * d_hi,
            "mcnemar_A_only": b, "mcnemar_B_only": c, "p_mcnemar": p_mc,
            "n_fold_pairs": len(d), "p_ttest": float(t_p), "p_wilcoxon": float(w_p),
            "p_nadeau_bengio": nb_p, "n_records": len(s0)}


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------
def summarize_models(runs: Dict[str, str], level="record") -> pd.DataFrame:
    rows = []
    for name, d in runs.items():
        df = load_level(d, level)
        fa = fold_acc(df)
        s0 = df[df["seed"] == df["seed"].min()]
        f0 = fold_acc(s0)
        acc, lo, hi = cluster_bootstrap_ci(s0)
        sec = binary_metrics(s0["label"].values, s0["prob"].values)   # pooled test folds, seed 0
        rows.append({"model": name, "acc_5fold_mean": 100 * f0.mean(), "acc_5fold_sd": 100 * f0.std(ddof=0),
                     "acc_repCV_mean": 100 * fa.mean(), "acc_repCV_sd": 100 * fa.std(ddof=0),
                     "n_fold_runs": len(fa), "acc_pooled": 100 * acc,
                     "ci_lo": 100 * lo, "ci_hi": 100 * hi, "n_records": len(s0),
                     "far": 100 * sec["far"], "frr": 100 * sec["frr"], "eer": 100 * sec["eer"],
                     "auc": sec["auc"]})
    return pd.DataFrame(rows).sort_values("acc_5fold_mean", ascending=False)


def pairwise(runs: Dict[str, str], families: Dict[str, List[Tuple[str, str]]], level="record"):
    cache = {n: load_level(d, level) for n, d in runs.items()}
    rows = []
    for fam, pairs in families.items():
        fam_rows = [compare(a, cache[a], b, cache[b]) for a, b in pairs]
        adj = holm([r["p_mcnemar"] for r in fam_rows])
        for r, pa in zip(fam_rows, adj):
            r["family"] = fam
            r["p_mcnemar_holm"] = pa
            r["significant_0.05"] = pa < 0.05
        rows += fam_rows
    return pd.DataFrame(rows)


def protocol_contrast(run_disjoint: str, run_shuffled: str, n_boot=N_BOOT) -> Dict:
    """Same model and data, two protocols (unpaired): window-level accuracy."""
    a = load_level(run_disjoint, "window")
    b = load_level(run_shuffled, "window")
    a0, b0 = a[a.seed == a.seed.min()], b[b.seed == b.seed.min()]
    acc_a, lo_a, hi_a = cluster_bootstrap_ci(a0)
    acc_b, lo_b, hi_b = cluster_bootstrap_ci(b0)
    na, (sa,) = _subject_sums(a0, ["correct"])
    nb, (sb,) = _subject_sums(b0, ["correct"])
    rng = np.random.RandomState(1)
    ia = rng.randint(0, len(na), (n_boot, len(na)))
    ib = rng.randint(0, len(nb), (n_boot, len(nb)))
    diff = sb[ib].sum(1) / nb[ib].sum(1) - sa[ia].sum(1) / na[ia].sum(1)
    return {"acc_disjoint": 100 * acc_a, "ci_disjoint": (100 * lo_a, 100 * hi_a),
            "acc_shuffled": 100 * acc_b, "ci_shuffled": (100 * lo_b, 100 * hi_b),
            "protocol_effect_pp": 100 * (acc_b - acc_a),
            "effect_ci_pp": (100 * np.percentile(diff, 2.5), 100 * np.percentile(diff, 97.5))}


def fmt_p(p: float) -> str:
    if p != p:
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def latex_table(summary: pd.DataFrame, tests: pd.DataFrame, path: str) -> None:
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Paired statistical comparisons (subject-disjoint 5-fold CV). "
             r"$\Delta$ = accuracy difference (A $-$ B) with subject-clustered bootstrap 95\% CI; "
             r"McNemar = exact test on per-recording predictions, Holm-corrected within each family; "
             r"NB = Nadeau--Bengio corrected $t$-test over 3$\times$5 repeated CV.}",
             r"\label{tab:stats}", r"\small",
             r"\begin{tabular}{llrrrr}", r"\hline",
             r"Model A & Model B & $\Delta$ (pp) & 95\% CI & McNemar $p$ & NB $p$ \\", r"\hline"]
    for _, r in tests.iterrows():
        lines.append(f"{r['A'].replace('_', ' ')} & {r['B'].replace('_', ' ')} & "
                     f"{r['delta_pp']:+.2f} & [{r['delta_ci_lo_pp']:+.2f}, {r['delta_ci_hi_pp']:+.2f}] & "
                     f"{fmt_p(r['p_mcnemar_holm'])} & {fmt_p(r['p_nadeau_bengio'])} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_macros(summary: pd.DataFrame, tests: pd.DataFrame, contrast: Dict | None, path: str) -> None:
    """
    One file holds every number the manuscript quotes, so the text, tables and
    figures can never disagree again (Comment 1.1). In the .tex preamble:
        \\input{results_macros}
    and in the text:  EEGNet reached \\res{EEGNet_z}{acc}\\% $\\pm$ \\res{EEGNet_z}{sd}\\%.
    """
    out = [r"% Auto-generated by stats.py - do not edit by hand.",
           r"\makeatletter",
           r"\newcommand{\res}[2]{\csname res@#1@#2\endcsname}"]

    def put(model, key, val):
        out.append(rf"\expandafter\def\csname res@{model}@{key}\endcsname{{{val}}}")

    for _, r in summary.iterrows():
        m = r["model"]
        put(m, "acc", f"{r['acc_5fold_mean']:.2f}")
        put(m, "sd", f"{r['acc_5fold_sd']:.2f}")
        put(m, "repacc", f"{r['acc_repCV_mean']:.2f}")
        put(m, "repsd", f"{r['acc_repCV_sd']:.2f}")
        put(m, "cilo", f"{r['ci_lo']:.2f}")
        put(m, "cihi", f"{r['ci_hi']:.2f}")
        put(m, "far", f"{r['far']:.1f}")
        put(m, "frr", f"{r['frr']:.1f}")
        put(m, "eer", f"{r['eer']:.1f}")
        put(m, "auc", f"{r['auc']:.3f}")
    for _, r in tests.iterrows():
        k = f"{r['A']}-vs-{r['B']}"
        put(k, "delta", f"{r['delta_pp']:.2f}")
        put(k, "cilo", f"{r['delta_ci_lo_pp']:.2f}")
        put(k, "cihi", f"{r['delta_ci_hi_pp']:.2f}")
        put(k, "p", fmt_p(r["p_mcnemar_holm"]).replace("$", ""))
    if contrast:
        put("protocol", "shuffled", f"{contrast['acc_shuffled']:.2f}")
        put("protocol", "disjoint", f"{contrast['acc_disjoint']:.2f}")
        put("protocol", "effect", f"{contrast['protocol_effect_pp']:.2f}")
        put("protocol", "cilo", f"{contrast['effect_ci_pp'][0]:.2f}")
        put("protocol", "cihi", f"{contrast['effect_ci_pp'][1]:.2f}")
    out.append(r"\makeatother")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


def run_all(runs: Dict[str, str], families: Dict[str, List[Tuple[str, str]]],
            contrast_runs: Tuple[str, str] | None = None, cfg=CFG):
    os.makedirs(cfg.results_dir, exist_ok=True)
    summary = summarize_models(runs)
    tests = pairwise(runs, families)
    contrast = protocol_contrast(*contrast_runs) if contrast_runs else None
    summary.to_csv(os.path.join(cfg.results_dir, "model_summary.csv"), index=False)
    tests.to_csv(os.path.join(cfg.results_dir, "pairwise_tests.csv"), index=False)
    if contrast:
        pd.DataFrame([contrast]).to_csv(os.path.join(cfg.results_dir, "protocol_contrast.csv"), index=False)
    latex_table(summary, tests, os.path.join(cfg.results_dir, "table_stats.tex"))
    write_macros(summary, tests, contrast, os.path.join(cfg.results_dir, "results_macros.tex"))
    pd.set_option("display.width", 200)
    print(summary.round(2).to_string(index=False))
    print()
    print(tests[["family", "A", "B", "delta_pp", "delta_ci_lo_pp", "delta_ci_hi_pp",
                 "p_mcnemar", "p_mcnemar_holm", "p_nadeau_bengio"]].round(4).to_string(index=False))
    if contrast:
        print(f"\nProtocol contrast (window level): shuffled {contrast['acc_shuffled']:.2f}% vs "
              f"disjoint {contrast['acc_disjoint']:.2f}% -> {contrast['protocol_effect_pp']:+.2f} pp "
              f"[{contrast['effect_ci_pp'][0]:+.2f}, {contrast['effect_ci_pp'][1]:+.2f}]")
    return summary, tests, contrast
