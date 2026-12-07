"""
export_folds.py — writes the TUABEXB fold assignments used in the paper.

Output: results/tuabexb_folds.csv with one row per recording:
  record, subject, label (0 = normal, 1 = abnormal), fold_seed0, fold_seed1, fold_seed2
Seed 0 is the original GroupKFold split used for every model; seeds 1-2 are the extra
repetitions used for EEGNet with and without z-score (Section 3.7).
Only record and subject identifiers from the TUH corpus are written, no EEG data.
"""
import os

import pandas as pd

from common import CFG, subject_folds


def run(cfg=CFG):
    rec = pd.read_csv(os.path.join(cfg.cache_dir, "records_index.csv"))
    out = rec[["record", "subject", "label"]].copy()
    for s in cfg.seeds:
        out[f"fold_seed{s}"] = subject_folds(rec, cfg.n_folds, s)
    os.makedirs(cfg.results_dir, exist_ok=True)
    path = os.path.join(cfg.results_dir, "tuabexb_folds.csv")
    out.to_csv(path, index=False)
    print(f"wrote {path}: {len(out)} recordings, {out['subject'].nunique()} subjects")
    return out


if __name__ == "__main__":
    run()
