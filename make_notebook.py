"""Generates run_revision.ipynb (the Colab driver). Run once: python make_notebook.py"""
import json

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md("""
# BSPC revision — BSPC-D-26-11837
Runs every experiment for the major revision, in order. Each step saves to Drive and **resumes** if the runtime disconnects: just re-run the cell.

| Step | Cell | Runtime (A100) | Answers |
|---|---|---|---|
| 0 | Setup + config | 2 min | — |
| 1 | Build window cache from EDFs | 3–5 h once (CPU-bound, any runtime) | — |
| 2 | Re-train with inner-validation early stopping | EEGNet ~15 min per protocol; replications 1–4 h total | 1.1, 1.3, 1.4 |
| 1b | Feature caches (PSD, DE, spectrograms) | ~10–20 min once (CPU) | — |
| 2b | SEED emotion protocol contrast | 10 min | 1.4 |
| 2c | SEED identity protocols | 20–40 min | 1.4 |
| 3 | Statistics + LaTeX macros | 2 min | 1.1, 1.3 |
| 3b | Tables, DET curves, operating points | 2 min | 1.1 |
| 4 | XAI: embeddings, IG, occlusion | 20–40 min | 1.5 |

Upload the `bspc-revision-code` folder to `MyDrive/BSPC_Revision/code` first.
""")

code("""
from google.colab import drive
drive.mount('/content/drive')
!pip -q install mne captum umap-learn
import sys, os
CODE = '/content/drive/MyDrive/BSPC_Revision/code'
sys.path.insert(0, CODE)
os.chdir(CODE)
!pip freeze > /content/drive/MyDrive/BSPC_Revision/requirements_used.txt
import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
""")

md("## Step 0 — Configuration (check every path)")
code("""
from common import CFG
CFG.dataset_csv       = '/content/drive/MyDrive/TUABEXB_Dataset/my_dataset_v5.csv'   # record list (path, filename, label, split)
CFG.seed_features_dir = '/content/drive/MyDrive/SEED_EEG/ExtractedFeatures_1s'
CFG.out_root          = '/content/drive/MyDrive/BSPC_Revision'
CFG.max_windows_per_record = 30      # None = every window (original study), needs a lot of RAM
CFG.seeds = [0, 1, 2]                # seed 0 = original GroupKFold split
CFG.make_dirs()
CFG.save(f'{CFG.out_root}/config_used.json')
print(CFG)
""")

md("""
## Step 1 — Build the window cache (once)
original pipeline: 21 ch → 100 Hz → 1–40 Hz IIR → ±800 µV clip → whole-recording z-score stats → 5 s / 50% windows.
Safe to stop and re-run: finished recordings are skipped. **Checkpoint:** record count = 2,993 (or note how many failed and why).
""")
code("""
from data_cache import build_cache, consolidate
build_cache()
consolidate()
""")

md("""
## Step 1b — Feature caches for the replication models (once)
PSD (Stergiadis), differential entropy (Wang) and 64×64 spectrograms (Yap, ResNet18, Hybrid), computed exactly as the original notebook did.
""")
code("""
from data_cache import build_features
build_features()
""")

md("""
## Step 2 — Re-train (clean model selection)
Order matters: the EEGNet runs are what everything else depends on, so run them first and check them before the replications.

**Checkpoint after 2a:** EEGNet_z disjoint seed 0 accuracy is plausible (expect high 70s to low 80s). If it is far off, stop and compare against the submitted pipeline before continuing.
""")
code("""
from train_cv import run_experiment
# 2a — the EEGNet runs (Comments 1.1, 1.3, 1.4, 1.5); results go to runs_v2/
_ = run_experiment('EEGNet_z',   'disjoint', seeds=[0, 1, 2])
_ = run_experiment('EEGNet_noz', 'disjoint', seeds=[0, 1, 2])
_ = run_experiment('EEGNet_z',   'segment_shuffled', seeds=[0])
""")
code("""
# 2b — replications and our other models, same folds (seed 0 = original split)
for exp in ['Alsumari2023', 'Yu2019', 'Stergiadis2022', 'Wang2020', 'Yap2023', 'Hybrid']:
    _ = run_experiment(exp, 'disjoint', seeds=[0])
""")

md("## Step 2b — SEED emotion task: subject-dependent vs subject-disjoint (Table 7, lower rows)")
code("""
import seed_protocol
seed_res = seed_protocol.run()   # prints mean ± SD for subject_dependent and disjoint
""")

md("## Step 2c — SEED identity recognition: random / cross-clip / cross-session (Table 7, upper rows)")
code("""
import seed_identity
id_res, id_summ = seed_identity.run()
""")

md("""
## Step 3 — Statistics (Comment 1.3) and the numbers file (Comment 1.1)
Writes `results/table_stats.tex` (Table 8) and `results/results_macros.tex`. Copy both into Overleaf.
""")
code("""
import os, stats
R = lambda e, p='disjoint': f'{CFG.runs_dir}/{e}__{p}'
runs = {e: R(e) for e in ['EEGNet_z', 'EEGNet_noz', 'Stergiadis2022', 'Wang2020', 'Yu2019',
                          'Yap2023', 'Alsumari2023', 'Hybrid'] if os.path.isdir(R(e))}
REPL = ['Yu2019', 'Wang2020', 'Yap2023', 'Stergiadis2022', 'Alsumari2023']
families = {
    'Z-score normalization': [('EEGNet_z', 'EEGNet_noz')],
    'Replicated methods (all pairs)': [(a, b) for i, a in enumerate(REPL) for b in REPL[i + 1:]],
    'Proposed models': [('Hybrid', 'EEGNet_z'), ('Hybrid', 'Yu2019'), ('EEGNet_z', 'Yu2019')],
}
families = {k: [p for p in v if p[0] in runs and p[1] in runs] for k, v in families.items()}
summary, tests, contrast = stats.run_all(runs, families, (R('EEGNet_z'), R('EEGNet_z', 'segment_shuffled')))
""")

md("""
## Step 3b — Replacements for the single-split tables/figures and the security metrics (Comment 1.1)
Per-class table (replaces Tables 4–6), confusion matrix (Figure 1), DET curves and FAR/FRR/EER for every model (Figure 7, Figure 5, Table 7 columns), all computed from the saved predictions.
""")
code("""
import report_figures
models7 = {k: v for k, v in runs.items() if k != 'EEGNet_noz'}      # the seven models of Table 5
t, cm, sec = report_figures.run(
    {'With z-score': R('EEGNet_z'), 'Without z-score': R('EEGNet_noz')},
    models7)
# Stakeholder operating points (Section 3.6.1): FRR at FAR <= 5/10 %, FAR at FRR <= 5/10 %
op = report_figures.operating_points(models7, path=f'{CFG.results_dir}/operating_points.csv')
print(op.round(1).to_string())
""")

md("## Step 4 — XAI (Comment 1.5, Direction B)")
code("""
import xai_embeddings, xai_attribution
emb = xai_embeddings.run(exp_name='EEGNet_z', seed=0, fold=0, max_windows=3000)
ch, rg, oc = xai_attribution.run(exp_name='EEGNet_z', seed=0)
emb
""")

md("## Step 5 — Export the fold assignments (released with the code)")
code("""
import export_folds
folds = export_folds.run()
""")

md("""
## Step 6 — Before submitting
Download the Overleaf project (Menu → Download → Source), upload it to `BSPC_Revision/paper`, then:
""")
code("""
!python check_numbers.py /content/drive/MyDrive/BSPC_Revision/paper
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "accelerator": "GPU", "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
with open("run_revision.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("wrote run_revision.ipynb")
