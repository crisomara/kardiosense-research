"""The run-4 ECG backbone: a 1-D residual network with self-attention and attention pooling.

Input: `sig` (batch, 12, 5000), ten seconds at 500 Hz in the lead order of `LEAD_NAMES`, and
`mask` (batch, 12), 1.0 for a lead that is present. Output: logits (batch, 7) in the order of
`CLASS_LABELS`, and the attention weights over time (batch, 79 for a 5,000-sample input).

Shape: stem Conv1d(12 -> 32, k=15, s=2) with batch norm, ReLU and max pooling; four residual
stages 32 -> 64 -> 128 -> 256 -> 256, each halving time; 4-head self-attention (256-d) on the
convolution output with a residual connection and layer norm; attention pooling to a 256-d
embedding; the lead mask projected to 32-d and concatenated; a two-layer head. 2,241,512
parameters.

Run 4 trained this network with no source conditioning (`n_sources` 0) and no amplitude
channel (`scale_channel` false). Both are recorded in the checkpoint config. A checkpoint that
needs either is refused by `from_config`, because this class does not build those layers.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from kardiosense_research.constants import CLASS_LABELS, N_CLASSES, N_LEADS

ARCHITECTURE = "KardioSenseECGModelV31"
EMBEDDING_DIM = 256


class ResBlock1D(nn.Module):
    """Two conv + batch-norm layers with dropout and a 1x1 projection shortcut."""

    def __init__(self, in_channels, out_channels, stride=1, kernel_size=7, dropout=0.3):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, stride=1, padding=padding, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.drop = nn.Dropout(dropout)
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        identity = self.skip(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)


class AttentionPool(nn.Module):
    """Softmax-weighted average over time; the weights are returned with the pooled vector."""

    def __init__(self, dim):
        super().__init__()
        self.a = nn.Linear(dim, 1)

    def forward(self, x):  # x: (batch, time, dim)
        weights = torch.softmax(self.a(x).squeeze(-1), dim=1)
        pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)
        return pooled, weights


class KardioSenseECGModelV31(nn.Module):
    """Input: sig (batch, 12, 5000) at 500 Hz and mask (batch, 12). Output: logits, attention."""

    def __init__(self, n_leads=N_LEADS, n_classes=N_CLASSES, dropout=0.3, label_names=CLASS_LABELS):
        super().__init__()
        self.n_leads, self.n_classes = n_leads, n_classes
        self.label_names = tuple(label_names)[:n_classes]

        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(3, stride=2, padding=1),
        )
        self.layer1 = ResBlock1D(32, 64, stride=2, dropout=dropout)
        self.layer2 = ResBlock1D(64, 128, stride=2, dropout=dropout)
        self.layer3 = ResBlock1D(128, 256, stride=2, dropout=dropout)
        self.layer4 = ResBlock1D(256, 256, stride=2, dropout=dropout)
        self.self_attn = nn.MultiheadAttention(256, 4, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(256)
        self.attn_pool = AttentionPool(256)
        self.mask_proj = nn.Sequential(nn.Linear(n_leads, 32), nn.ReLU())
        self.classifier = nn.Sequential(
            nn.Linear(256 + 32, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, n_classes)
        )

    def _pooled_embedding(self, sig):
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(sig)))))
        x = x.permute(0, 2, 1)
        attn_out, _ = self.self_attn(x, x, x)
        x = self.attn_norm(x + attn_out)
        return self.attn_pool(x)

    def forward(self, sig, mask):
        embedding, attn_weights = self._pooled_embedding(sig)
        parts = [embedding, self.mask_proj(mask)]
        return self.classifier(torch.cat(parts, dim=-1)), attn_weights

    def get_ecg_embedding(self, sig, mask=None):
        """The 256-d pooled embedding, taken before the lead mask reaches the head."""
        return self._pooled_embedding(sig)[0]

    def config(self) -> dict[str, Any]:
        return {
            "architecture": ARCHITECTURE,
            "n_leads": self.n_leads,
            "n_classes": self.n_classes,
            "label_names": list(self.label_names),
            "n_sources": 0,
            "scale_channel": False,
        }

    @classmethod
    def from_config(cls, config: dict[str, Any], dropout: float = 0.3) -> KardioSenseECGModelV31:
        """Build the network a checkpoint's `config` describes, refusing what this class cannot build."""
        if config.get("architecture", ARCHITECTURE) != ARCHITECTURE:
            raise ValueError(
                f"not a {ARCHITECTURE} checkpoint (architecture {config.get('architecture')!r})"
            )
        if config.get("scale_channel"):
            raise ValueError(
                "the checkpoint needs a per-lead amplitude channel, which this package does not build"
            )
        if int(config.get("n_sources", 0)) > 0:
            raise ValueError(
                "the checkpoint needs source conditioning, which this package does not build"
            )
        label_names = tuple(config["label_names"]) if config.get("label_names") else CLASS_LABELS
        return cls(
            n_leads=int(config.get("n_leads", N_LEADS)),
            n_classes=int(config.get("n_classes", N_CLASSES)),
            dropout=dropout,
            label_names=label_names,
        )


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
