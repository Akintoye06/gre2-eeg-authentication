"""
data_cache.py — Step 1: build a window cache from the TUABEXB EDF files.

Runs the preprocessing pipeline once (Section 3.3 of the manuscript):
  1. 21-channel 10-20 montage (TUH labels such as 'EEG FP1-REF' are matched)
  2. resample to 100 Hz
  3. 1-40 Hz IIR band-pass
  4. clip at +/-800 uV
  5. per-channel z-score statistics over the WHOLE recording (stored, applied at
     load time, so the same cache serves both the z-score and the no-z-score
     runs needed for Comment 1.3)
  6. 5 s windows with 50% overlap

Output (under CFG.cache_dir):
  records/<record>.npz     one file per recording (resumable: existing files are skipped)
  windows.npy              float16 [N, 21, 500], microvolts, after consolidate()
  windows_index.csv        one row per window: window, record, subject, label, split, start
  records_index.csv        one row per recording: record, subject, label, split, n_windows
  record_stats.npz         per-record channel mean/std (microvolts) for z-scoring

Usage (Colab):
  from data_cache import build_cache, consolidate
  build_cache()      # ~3-5 h once on Drive; safe to stop and resume
  consolidate()      # ~5 min
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

from common import (CFG, CHANNELS_1020, canonical_channel, record_from_filename,
                    subject_from_filename)


def preprocess_raw(raw, cfg=CFG):
    """
    Apply steps 1-4 to an MNE Raw object.
    Returns (data_uv [21, T] float32, present_mask [21] bool).
    Missing channels are filled with zeros and flagged in the mask.
    """
    import mne  # noqa: F401  (imported for side effects / clarity)

    canon = {canonical_channel(ch): ch for ch in raw.ch_names}
    picks = [canon[c] for c in CHANNELS_1020 if c in canon]
    raw = raw.copy().pick(picks)
    raw.load_data()
    if abs(raw.info["sfreq"] - cfg.sfreq) > 1e-6:
        raw.resample(cfg.sfreq, verbose=False)
    raw.filter(cfg.l_freq, cfg.h_freq, method="iir", verbose=False)
    got = raw.get_data() * 1e6  # volts -> microvolts
    got = np.clip(got, -cfg.clip_uv, cfg.clip_uv)

    data = np.zeros((len(CHANNELS_1020), got.shape[1]), dtype=np.float32)
    mask = np.zeros(len(CHANNELS_1020), dtype=bool)
    name_to_row = {canonical_channel(ch): i for i, ch in enumerate(raw.ch_names)}
    for j, c in enumerate(CHANNELS_1020):
        if c in name_to_row:
            data[j] = got[name_to_row[c]]
            mask[j] = True
    return data, mask


def window_starts(n_samples: int, cfg=CFG) -> np.ndarray:
    """Start indices of 5 s / 50% overlap windows, optionally thinned evenly."""
    win = int(cfg.window_sec * cfg.sfreq)
    step = int(win * (1 - cfg.overlap))
    if n_samples < win:
        return np.array([], dtype=int)
    starts = np.arange(0, n_samples - win + 1, step)
    m = cfg.max_windows_per_record
    if m is not None and len(starts) > m:
        keep = np.unique(np.linspace(0, len(starts) - 1, m).round().astype(int))
        starts = starts[keep]
    return starts


def process_record(path: str, cfg=CFG):
    import mne
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_edf(path, preload=False, verbose=False)
    data, mask = preprocess_raw(raw, cfg)
    mu = data.mean(axis=1)
    sd = data.std(axis=1)
    win = int(cfg.window_sec * cfg.sfreq)
    starts = window_starts(data.shape[1], cfg)
    windows = np.stack([data[:, s:s + win] for s in starts]).astype(np.float16) if len(starts) else \
        np.zeros((0, len(CHANNELS_1020), win), dtype=np.float16)
    return windows, starts, mu.astype(np.float32), sd.astype(np.float32), mask


def build_cache(cfg=CFG, limit: int | None = None) -> None:
    cfg.make_dirs()
    rec_dir = os.path.join(cfg.cache_dir, "records")
    os.makedirs(rec_dir, exist_ok=True)
    cfg.save(os.path.join(cfg.cache_dir, "cache_config.json"))

    df = pd.read_csv(cfg.dataset_csv)
    if limit:
        df = df.head(limit)
    n_done = n_err = 0
    t0 = time.time()
    for i, row in enumerate(df.itertuples(index=False)):
        rec = record_from_filename(row.filename)
        out = os.path.join(rec_dir, rec + ".npz")
        if os.path.exists(out):
            n_done += 1
            continue
        try:
            windows, starts, mu, sd, mask = process_record(row.path, cfg)
            np.savez(out, windows=windows, starts=starts, mu=mu, sd=sd, mask=mask,
                     label=int(row.label), split=str(getattr(row, "split", "")),
                     subject=subject_from_filename(row.filename))
            n_done += 1
        except Exception as e:  # keep going; failures are listed at the end
            n_err += 1
            print(f"  ERROR {rec}: {str(e)[:120]}")
        if (i + 1) % 50 == 0:
            rate = (time.time() - t0) / (i + 1)
            print(f"  {i + 1}/{len(df)} records  ({rate:.1f} s/record, "
                  f"~{rate * (len(df) - i - 1) / 60:.0f} min left)")
            sys.stdout.flush()
    print(f"Done: {n_done} cached, {n_err} errors.")


def consolidate(cfg=CFG) -> None:
    """Merge records/*.npz into one float16 memmap + index CSVs."""
    rec_dir = os.path.join(cfg.cache_dir, "records")
    files = sorted(f for f in os.listdir(rec_dir) if f.endswith(".npz"))
    if not files:
        raise RuntimeError(f"No cached records in {rec_dir}. Run build_cache() first.")

    total = 0
    meta = []
    for f in files:
        with np.load(os.path.join(rec_dir, f)) as z:
            n = z["windows"].shape[0]
            if n == 0:
                continue
            meta.append((f, n, z["windows"].shape[1:]))
            total += n
    shape = (total,) + tuple(meta[0][2])
    mm = np.lib.format.open_memmap(os.path.join(cfg.cache_dir, "windows.npy"),
                                   mode="w+", dtype=np.float16, shape=shape)
    widx, ridx, mus, sds, masks = [], [], [], [], []
    pos = 0
    for f, n, _ in meta:
        with np.load(os.path.join(rec_dir, f)) as z:
            rec = f[:-4]
            mm[pos:pos + n] = z["windows"]
            subj, lab, spl = str(z["subject"]), int(z["label"]), str(z["split"])
            for k in range(n):
                widx.append((pos + k, rec, subj, lab, spl, int(z["starts"][k])))
            ridx.append((rec, subj, lab, spl, n, len(ridx)))
            mus.append(z["mu"]); sds.append(z["sd"]); masks.append(z["mask"])
            pos += n
    mm.flush()
    pd.DataFrame(widx, columns=["window", "record", "subject", "label", "split", "start"]) \
        .to_csv(os.path.join(cfg.cache_dir, "windows_index.csv"), index=False)
    rdf = pd.DataFrame(ridx, columns=["record", "subject", "label", "split", "n_windows", "rec_idx"])
    rdf.to_csv(os.path.join(cfg.cache_dir, "records_index.csv"), index=False)
    np.savez(os.path.join(cfg.cache_dir, "record_stats.npz"),
             mu=np.stack(mus), sd=np.stack(sds), mask=np.stack(masks))
    print(f"Consolidated {len(rdf)} records, {total} windows -> {shape}, "
          f"{total * np.prod(shape[1:]) * 2 / 1e9:.2f} GB")
    print(rdf["label"].value_counts().rename({0: "normal", 1: "abnormal"}).to_string())
    print(f"Subjects: {rdf['subject'].nunique()}")


class WindowCache:
    """
    The consolidated cache, loaded into RAM.

    X(idx, zscore)  -> float32 array [len(idx), 21, 500]
       zscore=True  : per-channel z-score with whole-recording statistics (original 'optimized')
       zscore=False : raw volts, the original 'un-optimized' input (75.00% baseline)
    """

    def __init__(self, cfg=CFG, in_ram: bool = True):
        d = cfg.cache_dir
        self.windows = np.load(os.path.join(d, "windows.npy"), mmap_mode=None if in_ram else "r")
        self.index = pd.read_csv(os.path.join(d, "windows_index.csv"))
        self.records = pd.read_csv(os.path.join(d, "records_index.csv"))
        st = np.load(os.path.join(d, "record_stats.npz"))
        self.mu, self.sd = st["mu"], st["sd"]
        rec_pos = dict(zip(self.records["record"], self.records["rec_idx"]))
        self.win_rec_idx = self.index["record"].map(rec_pos).values
        self.sfreq = cfg.sfreq
        self.cache_dir = d

    def __len__(self):
        return len(self.index)

    def X(self, idx, zscore: bool = True) -> np.ndarray:
        idx = np.asarray(idx)
        x = self.windows[idx].astype(np.float32)
        if zscore:
            r = self.win_rec_idx[idx]
            sd = self.sd[r].copy()
            sd[sd < 1e-6] = 1.0
            x = (x - self.mu[r][:, :, None]) / sd[:, :, None]
        else:
            x = x * 1e-6  # back to volts, as the original study fed the un-normalized network
        return x

    def feat(self, name: str, idx) -> np.ndarray:
        """Precomputed features ('psd', 'de', 'spec') for window indices, as float32."""
        if not hasattr(self, "_feats"):
            self._feats = {}
        if name not in self._feats:
            path = os.path.join(self.cache_dir, "features", f"{name}.npy")
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} missing: run build_features() first (Step 1b).")
            self._feats[name] = np.load(path)
        return self._feats[name][np.asarray(idx)].astype(np.float32)


# ---------------------------------------------------------------------------
# Step 1b: features for the replication models, computed exactly as the
# original notebook did (from the z-scored 5 s windows):
#   psd  : scipy.signal.welch(fs=100, nperseg=100), 1-40 Hz bins  -> [N, 1, 21, 40]
#   de   : 4th-order Butterworth band-pass + filtfilt per band,
#          DE = 0.5*log(2*pi*e*var), bands 1-4,4-8,8-13,13-30,30-40 -> [N, 21, 5]
#   spec : scipy.signal.stft(nperseg=100, noverlap=50), |Z|^2 first 40 bins,
#          log1p, mean over channels, min-max, bilinear resize -> [N, 1, 64, 64]
# ---------------------------------------------------------------------------
FREQ_BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 40)]


def _psd(x):
    from scipy.signal import welch
    freqs, p = welch(x, fs=100, nperseg=100, axis=-1)
    m = (freqs >= 1) & (freqs <= 40)
    return p[..., m][..., :40][:, None].astype(np.float32)


def _de(x):
    from scipy.signal import butter, filtfilt
    out = np.empty(x.shape[:2] + (len(FREQ_BANDS),), dtype=np.float32)
    for b, (lo, hi) in enumerate(FREQ_BANDS):
        bc, ac = butter(4, [lo / 50.0, hi / 50.0], btype="band")
        v = np.var(filtfilt(bc, ac, x, axis=-1), axis=-1) + 1e-8
        out[..., b] = 0.5 * np.log(2 * np.pi * np.e * v)
    return out


def _spec(x, img=64):
    import torch
    import torch.nn.functional as F
    from scipy.signal import stft
    _, _, Z = stft(x, fs=100, nperseg=100, noverlap=50, axis=-1)
    s = np.log1p(np.abs(Z[..., :40, :]) ** 2).mean(axis=1)           # [N, 40, frames]
    lo = s.min(axis=(1, 2), keepdims=True)
    hi = s.max(axis=(1, 2), keepdims=True)
    s = (s - lo) / (hi - lo + 1e-8)
    t = F.interpolate(torch.from_numpy(s.astype(np.float32)).unsqueeze(1), size=(img, img),
                      mode="bilinear", align_corners=False)
    return t.numpy().astype(np.float16)


def build_features(cfg=CFG, chunk: int = 4000, which=("psd", "de", "spec")) -> None:
    cache = WindowCache(cfg, in_ram=False)
    fdir = os.path.join(cfg.cache_dir, "features")
    os.makedirs(fdir, exist_ok=True)
    N = len(cache)
    makers = {"psd": (_psd, (1, 21, 40), np.float32),
              "de": (_de, (21, 5), np.float32),
              "spec": (_spec, (1, 64, 64), np.float16)}
    for name in which:
        path = os.path.join(fdir, f"{name}.npy")
        if os.path.exists(path):
            print(f"  {name}: exists, skipping")
            continue
        fn, shape, dt = makers[name]
        tmp = path + ".partial"
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=dt, shape=(N,) + shape)
        t0 = time.time()
        for s in range(0, N, chunk):
            idx = np.arange(s, min(s + chunk, N))
            mm[idx] = fn(cache.X(idx, zscore=True))
            if (s // chunk) % 5 == 0:
                print(f"  {name}: {min(s + chunk, N)}/{N} windows ({time.time() - t0:.0f}s)")
        mm.flush()
        del mm
        os.replace(tmp, path)
        print(f"  {name}: done -> {path}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    build_cache()
    consolidate()
