"""
common.py — shared configuration and helpers for the BSPC revision experiments.

Every script imports from here, so paths, channel order, fold assignment and
seeds are defined exactly once. Edit the CONFIG block below (or override the
values from the driver notebook) before running anything.

Revision: BSPC-D-26-11837 ("Benchmarking EEG-Based Authentication at Clinical
Scale: A Reproducibility Study").
"""
from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG — edit these for your Drive layout
# ---------------------------------------------------------------------------


@dataclass
class Config:
    # Inputs
    dataset_csv: str = "/content/drive/MyDrive/TUABEXB_Dataset/my_dataset_v3.csv"
    seed_features_dir: str = "/content/drive/MyDrive/SEED_EEG/ExtractedFeatures_1s"

    # Outputs (everything the revision produces lives under this folder)
    out_root: str = "/content/drive/MyDrive/BSPC_Revision"

    # Preprocessing (Section 3.3 of the manuscript — original pipeline)
    sfreq: int = 100
    l_freq: float = 1.0
    h_freq: float = 40.0
    clip_uv: float = 800.0
    window_sec: float = 5.0
    overlap: float = 0.5
    # The original study used every window of every recording. That can be tens of GB, so
    # the cache keeps at most this many evenly spaced windows per recording.
    # Set to None to keep all windows (needs a high-RAM runtime).
    max_windows_per_record: Optional[int] = 30

    # Cross-validation
    n_folds: int = 5
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    inner_val_frac: float = 0.15   # share of TRAINING subjects held out for early stopping

    # Training defaults (EEGNet, Table 2 of the manuscript)
    epochs: int = 100
    patience: int = 10
    batch_size: int = 128
    lr: float = 1e-3
    num_workers: int = 2

    @property
    def cache_dir(self) -> str:
        return os.path.join(self.out_root, "cache")

    @property
    def runs_dir(self) -> str:
        # "runs_v2": runs with the original (separable) EEGNet and replication models.
        # The first EEGNet runs (Nov 30, non-separable EEGNet) stay in "runs".
        return os.path.join(self.out_root, "runs_v2")

    @property
    def results_dir(self) -> str:
        return os.path.join(self.out_root, "results")

    @property
    def figures_dir(self) -> str:
        return os.path.join(self.out_root, "figures")

    def make_dirs(self) -> None:
        for d in (self.out_root, self.cache_dir, self.runs_dir,
                  self.results_dir, self.figures_dir):
            os.makedirs(d, exist_ok=True)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


CFG = Config()

# ---------------------------------------------------------------------------
# Channels and scalp regions
# ---------------------------------------------------------------------------

# 21-channel International 10-20 montage, in the order used by the original study.
CHANNELS_1020 = [
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ", "A1", "A2",
]

# Scalp regions used for the channel-importance analysis (Comment 1.5).
# A1/A2 are ear (reference) electrodes, kept separate so they are not
# mistaken for cortical sources.
REGIONS: Dict[str, List[str]] = {
    "Frontal":   ["FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"],
    "Central":   ["C3", "C4", "CZ"],
    "Temporal":  ["T3", "T4", "T5", "T6"],
    "Parietal":  ["P3", "P4", "PZ"],
    "Occipital": ["O1", "O2"],
    "Ear (A1/A2)": ["A1", "A2"],
}

# Frequency bands for the band-occlusion analysis (upper edge 40 Hz = filter).
BANDS: Dict[str, tuple] = {
    "Delta (1-4 Hz)":   (1.0, 4.0),
    "Theta (4-8 Hz)":   (4.0, 8.0),
    "Alpha (8-13 Hz)":  (8.0, 13.0),
    "Beta (13-30 Hz)":  (13.0, 30.0),
    "Gamma (30-40 Hz)": (30.0, 40.0),
}

# Old 10-20 names -> names MNE's standard_1020 montage uses (for topomaps).
MNE_NAME = {"FP1": "Fp1", "FP2": "Fp2", "FZ": "Fz", "CZ": "Cz", "PZ": "Pz",
            "T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def mne_channel_name(ch: str) -> str:
    """Original channel name -> MNE standard_1020 name."""
    if ch in MNE_NAME:
        return MNE_NAME[ch]
    return ch[0] + ch[1:].lower() if len(ch) > 1 else ch


_TUH_STRIP = re.compile(r"^(EEG\s+)|(-REF|-LE|-AR|-AVG)$", re.IGNORECASE)
_ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


def canonical_channel(name: str) -> str:
    """'EEG FP1-REF' -> 'FP1'; 'T7' -> 'T3'. Used to match TUH channel labels."""
    n = name.strip().upper()
    n = re.sub(r"^EEG\s+", "", n)
    n = re.sub(r"-(REF|LE|AR|AVG)$", "", n)
    n = n.replace(" ", "")
    return _ALIASES.get(n, n)


# ---------------------------------------------------------------------------
# Subjects, seeds, folds
# ---------------------------------------------------------------------------


def subject_from_filename(fname: str) -> str:
    """TUH filenames look like 'aaaaakvr_s001_t000.edf' -> subject 'aaaaakvr'."""
    return os.path.basename(str(fname)).split("_")[0]


def record_from_filename(fname: str) -> str:
    """'aaaaakvr_s001_t000.edf' -> 'aaaaakvr_s001_t000'."""
    return os.path.splitext(os.path.basename(str(fname)))[0]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


def subject_folds(records: pd.DataFrame, n_folds: int, seed: int) -> np.ndarray:
    """
    Assign every RECORD to a test fold so that no subject appears in two folds.

    seed 0 reproduces sklearn.GroupKFold exactly (the split used in the
    original submission). Other seeds shuffle the subject order first and then
    balance folds by number of records, which gives the repeated
    cross-validation used for the paired tests (3 seeds x 5 folds = 15 pairs).

    records: one row per recording with a 'subject' column.
    Returns an int array (len(records),) with the fold id of each record.
    """
    from sklearn.model_selection import GroupKFold

    groups = records["subject"].values
    fold_of = np.empty(len(records), dtype=int)
    if seed == 0:
        for k, (_, test_idx) in enumerate(GroupKFold(n_splits=n_folds).split(records, groups=groups)):
            fold_of[test_idx] = k
        return fold_of

    rng = np.random.RandomState(seed)
    subj, counts = np.unique(groups, return_counts=True)
    order = rng.permutation(len(subj))
    # Largest subjects first (after shuffling ties), greedy into the lightest fold.
    order = order[np.argsort(-counts[order], kind="stable")]
    load = np.zeros(n_folds)
    subj_fold = {}
    for i in order:
        k = int(np.argmin(load))
        subj_fold[subj[i]] = k
        load[k] += counts[i]
    fold_of[:] = [subj_fold[s] for s in groups]
    return fold_of


def inner_validation_subjects(train_subjects: np.ndarray, frac: float, seed: int) -> set:
    """Pick a share of the TRAINING subjects for early stopping (never test subjects)."""
    rng = np.random.RandomState(10_000 + seed)
    uniq = np.unique(train_subjects)
    n_val = max(1, int(round(frac * len(uniq))))
    return set(rng.choice(uniq, size=n_val, replace=False))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def binary_metrics(y_true: np.ndarray, prob1: np.ndarray) -> Dict[str, float]:
    """Accuracy, balanced accuracy, AUC, macro F1, EER and Cohen's kappa."""
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 cohen_kappa_score, f1_score, roc_auc_score,
                                 roc_curve)
    y_true = np.asarray(y_true).astype(int)
    prob1 = np.asarray(prob1, dtype=float)
    pred = (prob1 >= 0.5).astype(int)
    out = {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "f1_macro": f1_score(y_true, pred, average="macro"),
        "kappa": cohen_kappa_score(y_true, pred),
        "n": int(len(y_true)),
        # Paper convention: positive class = abnormal = unauthorized attempt.
        # FAR = intruders admitted = 1 - abnormal recall; FRR = valid users rejected = 1 - normal recall.
        "far": float(((pred == 0) & (y_true == 1)).sum() / max((y_true == 1).sum(), 1)),
        "frr": float(((pred == 1) & (y_true == 0)).sum() / max((y_true == 0).sum(), 1)),
    }
    if len(np.unique(y_true)) == 2:
        out["auc"] = roc_auc_score(y_true, prob1)
        fpr, tpr, _ = roc_curve(y_true, prob1)
        fnr = 1 - tpr
        i = int(np.argmin(np.abs(fpr - fnr)))
        out["eer"] = float((fpr[i] + fnr[i]) / 2)
    else:
        out["auc"] = float("nan")
        out["eer"] = float("nan")
    return out


def chance_corrected(acc: float, n_classes: int) -> float:
    """Kappa-style rescaling for balanced classes: 0 = chance, 1 = perfect."""
    chance = 1.0 / n_classes
    return (acc - chance) / (1.0 - chance)


def save_json(obj, path: str) -> None:
    def _default(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)
