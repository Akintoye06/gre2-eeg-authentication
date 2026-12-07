"""
models.py — architectures and replication configurations.

Every architecture below is taken from the notebook that produced the
submitted results (Colab Notebooks/EEG_Authentication_TUAB_Replication_Study.ipynb,
Jun 7 2026). Only the training protocol changes in the revision (inner-validation
early stopping instead of keeping the best test-fold epoch).

Each model declares the inputs it needs in `inputs`:
    'raw'   cached 5 s window, [B, C, 500] (channel subset applied)
    'psd'   Welch PSD, [B, 1, 21, 40]          (Stergiadis)
    'de'    differential entropy, [B, 21, 5]   (Wang)
    'spec'  channel-averaged STFT image, [B, 1, 64, 64] (Yap, ResNet18, Hybrid)
and implements forward(*inputs) -> logits [B, 2] and features(*inputs) -> [B, D].
"""
from __future__ import annotations

import torch
import torch.nn as nn

from common import CHANNELS_1020


# ---------------------------------------------------------------------------
# EEGNet with depthwise + separable convolution (Lawhern et al., 2018),
# exactly as in the original notebook: F1=8, D=2, F2=16, kernel 50, dropout 0.5
# ---------------------------------------------------------------------------
class EEGNet(nn.Module):
    inputs = ("raw",)

    def __init__(self, n_channels=21, n_timepoints=500, n_classes=2,
                 F1=8, D=2, kernel_length=50, dropout=0.50):
        super().__init__()
        F2 = F1 * D
        self.conv1 = nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv2 = nn.Conv2d(F1, F2, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F2)
        self.elu = nn.ELU()
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout)
        self.sep_conv = nn.Conv2d(F2, F2, (1, 16), padding=(0, 8), groups=F2, bias=False)
        self.conv3 = nn.Conv2d(F2, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout)
        self.feat_dim = F2 * (n_timepoints // 32)
        self.clf = nn.Linear(self.feat_dim, n_classes)

    def features(self, x):
        x = x.unsqueeze(1)
        x = self.bn1(self.conv1(x))
        x = self.drop1(self.pool1(self.elu(self.bn2(self.conv2(x)))))
        x = self.drop2(self.pool2(self.elu(self.bn3(self.conv3(self.sep_conv(x))))))
        return x.flatten(1)

    def forward(self, x):
        return self.clf(self.features(x))


# ---------------------------------------------------------------------------
# Stergiadis et al. (2022): Welch PSD (21 x 40) -> 2-D CNN -> 2-layer BiLSTM
# ---------------------------------------------------------------------------
class PSDCNNLSTM(nn.Module):
    inputs = ("psd",)

    def __init__(self, n_channels=21, n_freqs=40, n_classes=2, **_):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
        )
        flat = 128 * (n_channels // 4) * (n_freqs // 4)
        self.lstm = nn.LSTM(flat, 64, num_layers=2, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(128, n_classes)

    def features(self, psd):
        h = self.cnn(psd).view(psd.size(0), 1, -1)
        out, _ = self.lstm(h)
        return out[:, -1, :]

    def forward(self, psd):
        return self.classifier(self.features(psd))


# ---------------------------------------------------------------------------
# Wang et al. (2020): EEGNet branch + differential-entropy branch, late fusion
# ---------------------------------------------------------------------------
class EEGNetDEFusion(nn.Module):
    inputs = ("raw", "de")

    def __init__(self, n_channels=21, n_timepoints=500, n_classes=2, **_):
        super().__init__()
        self.eegnet = EEGNet(n_channels, n_timepoints, n_classes)
        self.de_proj = nn.Linear(21 * 5, 32)
        self.classifier = nn.Linear(self.eegnet.feat_dim + 32, n_classes)

    def features(self, raw, de):
        return torch.cat([self.eegnet.features(raw), self.de_proj(de.flatten(1))], dim=1)

    def forward(self, raw, de):
        return self.classifier(self.features(raw, de))


# ---------------------------------------------------------------------------
# ResNet18 on 64 x 64 channel-averaged spectrograms (Yap et al. replication
# and ResNet18 standalone). First conv: RGB ImageNet weights averaged.
# ---------------------------------------------------------------------------
def _resnet18_gray(pretrained=True):
    import torchvision.models as tvm
    try:
        net = tvm.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    except Exception:  # offline
        net = tvm.resnet18(weights=None)
    w = net.conv1.weight.data.mean(dim=1, keepdim=True)
    net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    net.conv1.weight.data = w
    return net


class ResNet18Spec(nn.Module):
    inputs = ("spec",)

    def __init__(self, n_classes=2, pretrained=True, **_):
        super().__init__()
        net = _resnet18_gray(pretrained)
        net.fc = nn.Identity()
        self.backbone = net
        self.fc = nn.Linear(512, n_classes)

    def features(self, spec):
        return self.backbone(spec)

    def forward(self, spec):
        return self.fc(self.features(spec))


# ---------------------------------------------------------------------------
# Hybrid fusion (ours): EEGNet branch + ResNet18 branch -> MLP -> 2-layer BiLSTM
# ---------------------------------------------------------------------------
class HybridEEGNet(nn.Module):
    inputs = ("raw", "spec")

    def __init__(self, n_channels=21, n_timepoints=500, n_classes=2, pretrained=True, **_):
        super().__init__()
        self.eegnet = EEGNet(n_channels, n_timepoints, n_classes)
        res = _resnet18_gray(pretrained)
        self.resnet_branch = nn.Sequential(*list(res.children())[:-1])
        self.fusion_cnn = nn.Sequential(
            nn.Linear(self.eegnet.feat_dim + 512, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.lstm = nn.LSTM(128, 64, num_layers=2, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(128, n_classes)

    def features(self, raw, spec):
        r = self.resnet_branch(spec).flatten(1)
        fused = self.fusion_cnn(torch.cat([self.eegnet.features(raw), r], dim=1)).unsqueeze(1)
        out, _ = self.lstm(fused)
        return out[:, -1, :]

    def forward(self, raw, spec):
        return self.classifier(self.features(raw, spec))

    def param_groups(self, lr):
        """Original layer-wise learning rates: ResNet branch lr, everything else 5 x lr."""
        res = list(self.resnet_branch.parameters())
        ids = {id(p) for p in res}
        other = [p for p in self.parameters() if id(p) not in ids]
        return [{"params": res, "lr": lr}, {"params": other, "lr": lr * 5}]


MODEL_CLASSES = {
    "EEGNet": EEGNet,
    "PSD_CNN_LSTM": PSDCNNLSTM,
    "EEGNet_DE": EEGNetDEFusion,
    "ResNet18": ResNet18Spec,
    "Hybrid": HybridEEGNet,
}

# ---------------------------------------------------------------------------
# Experiments. All use 5 s windows (as the original runs did).
# channels: None = all 21. Replications use the closest TUABEXB (10-20) equivalents
# of each source study's electrodes (state these in Table 3 as approximations):
#   Alsumari et al. (2023): PhysioNet channels 45 (TP7) and 64 (Iz) -> T3 + O1
#     (TUABEXB has no TP7 and no midline occipital channel).
#   Yu et al. (2019): SSVEP, occipito-parietal montage -> O1, O2, P3, P4, PZ, T5, T6, CZ.
# The original runs used indices [0, 13] (FP1 + T4) and [0, 13, 2, 11, 4, 9, 6, 7]
# (FP1, T4, F3, F8, C3, O2, P3, P4), which match neither source study.
# ---------------------------------------------------------------------------
EXPERIMENTS = {
    # Ours
    "EEGNet_z":       dict(model="EEGNet", channels=None, optimizer="Adam", lr=1e-3, batch_size=128, zscore=True),
    "EEGNet_noz":     dict(model="EEGNet", channels=None, optimizer="Adam", lr=1e-3, batch_size=128, zscore=False),
    "ResNet18":       dict(model="ResNet18", channels=None, optimizer="Adam", lr=1e-4, batch_size=32, zscore=True),
    "Hybrid":         dict(model="Hybrid", channels=None, optimizer="Adam", lr=1e-4, batch_size=32, zscore=True,
                           scheduler="plateau"),
    # Replications (Table 3)
    "Alsumari2023":   dict(model="EEGNet", channels=["T3", "O1"], optimizer="Adam", lr=1e-3, batch_size=32, zscore=True),
    "Yu2019":         dict(model="EEGNet", channels=["O1", "O2", "P3", "P4", "PZ", "T5", "T6", "CZ"],
                           optimizer="Adam", lr=5e-4, batch_size=16, zscore=True),
    "Stergiadis2022": dict(model="PSD_CNN_LSTM", channels=None, optimizer="Adam", lr=1e-3, batch_size=32, zscore=True),
    "Wang2020":       dict(model="EEGNet_DE", channels=None, optimizer="Adam", lr=1e-3, batch_size=32, zscore=True),
    "Yap2023":        dict(model="ResNet18", channels=None, optimizer="Adam", lr=1e-4, batch_size=32, zscore=True),
}
for _e in EXPERIMENTS.values():
    _e.setdefault("window_sec", 5.0)


def channel_indices(channels):
    if channels is None:
        return list(range(len(CHANNELS_1020)))
    return [CHANNELS_1020.index(c) for c in channels]


def build_model(exp: dict, sfreq: int = 100) -> nn.Module:
    n_ch = len(channel_indices(exp.get("channels")))
    n_t = int(exp.get("window_sec", 5.0) * sfreq)
    return MODEL_CLASSES[exp["model"]](n_channels=n_ch, n_timepoints=n_t)


def model_inputs(exp: dict):
    return MODEL_CLASSES[exp["model"]].inputs


def adapt_input(x, exp: dict, sfreq: int = 100):
    """Raw cached windows [N, 21, 500] -> channel subset. Returns (x, 1) for compatibility."""
    import numpy as np
    idx = channel_indices(exp.get("channels"))
    return np.ascontiguousarray(np.asarray(x)[:, idx, :]), 1
