# GRE II — Benchmarking EEG-Based Authentication at Clinical Scale
### Model Complexity, Traditional Classifiers, and Convergence Failure Under Subject-Disjoint Evaluation

**University of North Florida — School of Computing / School of Engineering**
Akintoye Oyedola · Zornitza Prodanoff · Hemani Kaushal

---

This repository contains the experimental code for **GRE II**, a follow-up study extending the GRE I reproducibility benchmark to include three additional model classes: CNN-LSTM, Support Vector Machine, and Random Forest. All five models are evaluated on the complete 2,993-record `01_tcp_ar` montage of the TUABEXB corpus under identical 5-fold subject-disjoint cross-validation.

The companion GRE I repository is available at:
[github.com/Akintoye06/eeg-authentication-reproducibility](https://github.com/Akintoye06/eeg-authentication-reproducibility)

---

## Results Summary

All models were trained and evaluated on the complete 2,993-record TUABEXB corpus (`01_tcp_ar` montage, v3.0.1) under 5-fold subject-disjoint cross-validation. Per-channel z-score normalization was applied to all experiments.

| Model | Accuracy | AUC-ROC | F1 | EER | Parameters | Train/fold |
|---|---|---|---|---|---|---|
| **EEGNet** ★ | **78.88% ±1.26%** | 0.8632 | 0.7869 | 21.28% | 1,714 | 52s (A100) |
| CNN-LSTM | 78.28% ±0.82% | 0.8597 | 0.7790 | 22.16% | 116,482 | 55s (A100) |
| ResNet18 | 71.13% ±1.11% | 0.7855 | 0.7081 | 28.68% | 11.2M | 472s (L4) |
| Random Forest | 57.15% ±0.89% | 0.5991 | 0.5678 | 42.72% | N/A | 117s (CPU) |
| SVM (LinearSVC) † | 49.49% ±0.82% | 0.5024 | 0.3798 | 49.93% | N/A | 834s (CPU) |

† SVM failed to converge at both max_iter=2000 and max_iter=5000. Results are near random chance (50%) — see notebook 11 for the full convergence analysis.

**Key findings:**
- CNN-LSTM matches EEGNet within 0.60pp despite having 68× more parameters (116,482 vs 1,714), confirming that architectural complexity beyond a compact single-stream model provides no measurable benefit at clinical scale.
- SVM convergence failure at both iteration limits demonstrates that raw flattened EEG features (8,400 dimensions) are not linearly separable at this scale — deep learning is necessary for this task.
- ResNet18 is 9× slower per training fold than EEGNet and CNN-LSTM while delivering 7.75pp lower accuracy, confirming that ImageNet transfer learning does not generalize to clinical EEG spectrograms.
- EEGNet at 0.510ms single-sample inference is effectively real-time capable.

---

## Notebook Overview

All experiments run in Google Colab Pro. The notebooks are numbered sequentially and must be run in order — each builds on the outputs of the previous.

| Notebook | Purpose | Runtime | GPU |
|---|---|---|---|
| `05_corpus_expansion.ipynb` | Confirm corpus size, build `my_dataset_v5.csv` | ~5 min | No |
| `06_normalization_comparison.ipynb` | Compare 4 normalization strategies via MATLAB outputs | ~30 min | Optional |
| `07_preprocessing_pipeline.ipynb` | Preprocess 2,993 recordings → 14,965 tensors | ~4-5 hrs | Yes (T4+) |
| `08_eegnet_full_corpus.ipynb` | EEGNet 5-fold CV, DET curves, latency | ~5 min | Yes (A100) |
| `09_resnet18_full_corpus.ipynb` | ResNet18 STFT, 5-fold CV, DET curves, latency | ~40 min | Yes (A100/L4) |
| `10_cnnlstm_full_corpus.ipynb` | CNN-LSTM 5-fold CV, DET curves, latency | ~5 min | Yes (A100) |
| `11_svm_rf_full_corpus.ipynb` | SVM + RF 5-fold CV, DET curves, latency | ~20 min | No (CPU) |

**Note on runtimes:** Notebooks 08 and 10 are fast because all tensors are cached to RAM before training, eliminating Drive I/O. The 4-5 hour runtime for notebook 07 is a one-time preprocessing cost.

---

## Dataset

This study uses the **TUABEXB** (Temple University Hospital Abnormal EEG Balanced Corpus), specifically the complete `01_tcp_ar` montage of version 3.0.1.

- **2,993 recordings** — 1,521 normal / 1,472 abnormal
- **Access:** Apply at [https://isip.piconepress.com/projects/tuh_eeg/](https://isip.piconepress.com/projects/tuh_eeg/)
- Data is not included in this repository. Set `DATASET_ROOT` in each notebook's Cell 1 to your local Drive path after downloading.

---

## Preprocessing

Standardized pipeline applied to all models:

1. Channel selection: 21-channel International 10-20 montage
2. Resampling: downsampled to 100 Hz
3. Normalization: per-channel z-score (confirmed winner in notebook 06)
4. Artifact removal: bandpass filtering (1–40 Hz), clipping at ±800 µV
5. Windowing: 4-second windows, 50% overlap → **14,965 tensors of shape [21 × 400]**

SVM and RF additionally flatten each tensor to a 1D vector of 8,400 features.

---

## Environment

```
Python        3.12.13
PyTorch       2.11.0+cu128
CUDA          12.8
scikit-learn  1.x
MNE-Python    1.6+
Google Colab Pro (A100-SXM4-40/80GB, L4, T4)
```

A `timing.py` module is used across all training notebooks to measure GPU-synchronized wall-clock time per pipeline phase. It must be placed in your `DATASET_ROOT` directory on Drive before running notebooks 07–11.

---

## Repository Structure

```
gre2-eeg-authentication/
├── 05_corpus_expansion.ipynb
├── 06_normalization_comparison.ipynb
├── 07_preprocessing_pipeline.ipynb
├── 08_eegnet_full_corpus.ipynb
├── 09_resnet18_full_corpus.ipynb
├── 10_cnnlstm_full_corpus.ipynb
├── 11_svm_rf_full_corpus.ipynb
└── README.md
```

Results CSVs (`eegnet_results.csv`, `resnet18_results.csv`, `cnnlstm_results.csv`, `svm_results.csv`, `rf_results.csv`), DET curve figures, and timing logs are written to your Google Drive during each notebook run and are not included in this repository.

---

## Citation

If you use this code or results in your work, please cite the companion GRE I paper (under review) and this repository:

```
Oyedola, A., Prodanoff, Z., & Kaushal, H. (2026). Benchmarking EEG-Based
Authentication at Clinical Scale: Model Complexity, Traditional Classifiers,
and Convergence Failure Under Subject-Disjoint Evaluation. University of
North Florida. https://github.com/Akintoye06/gre2-eeg-authentication
```

---

## Contact

Akintoye Oyedola — akinoyedola@gmail.com
ORCID: [0009-0002-5919-6928](https://orcid.org/0009-0002-5919-6928)
