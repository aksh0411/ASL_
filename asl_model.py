"""Shared PyTorch ASL classifiers (Conv1D+BiLSTM for words, MLP for A-Z letters)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from asl_features import DEFAULT_SEQ_LEN, NUM_FEATURES, NUM_HAND_FEATURES


class ASLSequenceClassifier(nn.Module):
    """Temporal Conv1D + Bidirectional LSTM network for word landmark sequences."""

    def __init__(
        self,
        num_classes: int,
        input_dim: int = NUM_FEATURES,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_p = dropout

        self.stem = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.transpose(1, 2)).transpose(1, 2)
        seq_out, _ = self.lstm(h)
        mean_pool = seq_out.mean(dim=1)
        last_step = seq_out[:, -1, :]
        pooled = torch.cat([mean_pool, last_step], dim=1)
        return self.head(pooled)


class AlphabetMLP(nn.Module):
    """Compact MLP for 26 static ASL alphabet letters from 21 hand landmarks (63 dims)."""

    def __init__(self, num_classes: int = 26, input_dim: int = NUM_HAND_FEATURES) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def save_checkpoint(
    model: ASLSequenceClassifier,
    labels: list[str],
    checkpoint_path: str | Path,
    labels_path: str | Path | None = None,
    seq_len: int = DEFAULT_SEQ_LEN,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    """Save word-model weights, architecture config, and label list."""
    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "state_dict": model.state_dict(),
        "config": {
            "arch": "sequence_bilstm",
            "num_classes": model.num_classes,
            "input_dim": model.input_dim,
            "hidden_dim": model.hidden_dim,
            "num_layers": model.num_layers,
            "dropout": model.dropout_p,
            "seq_len": seq_len,
        },
        "labels": list(labels),
        "meta": extra_meta or {},
    }
    torch.save(payload, ckpt_path)

    if labels_path is not None:
        lbl_path = Path(labels_path)
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.write_text(
            json.dumps({str(i): name for i, name in enumerate(labels)}, indent=2),
            encoding="utf-8",
        )


def load_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[ASLSequenceClassifier, list[str], dict[str, Any]]:
    """Load a saved ASLSequenceClassifier checkpoint for inference."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = payload["config"]
    model = ASLSequenceClassifier(
        num_classes=int(cfg["num_classes"]),
        input_dim=int(cfg["input_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        num_layers=int(cfg["num_layers"]),
        dropout=float(cfg.get("dropout", 0.25)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, list(payload["labels"]), cfg


def save_alphabet_checkpoint(
    model: AlphabetMLP,
    labels: list[str],
    checkpoint_path: str | Path,
    labels_path: str | Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    """Save AlphabetMLP weights and label map."""
    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "config": {
            "arch": "alphabet_mlp",
            "num_classes": model.num_classes,
            "input_dim": model.input_dim,
        },
        "labels": list(labels),
        "meta": extra_meta or {},
    }
    torch.save(payload, ckpt_path)
    if labels_path is not None:
        lbl_path = Path(labels_path)
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.write_text(
            json.dumps({str(i): name for i, name in enumerate(labels)}, indent=2),
            encoding="utf-8",
        )


def load_alphabet_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[AlphabetMLP, list[str], dict[str, Any]]:
    """Load a saved AlphabetMLP checkpoint for inference."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = payload["config"]
    model = AlphabetMLP(
        num_classes=int(cfg["num_classes"]),
        input_dim=int(cfg.get("input_dim", NUM_HAND_FEATURES)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, list(payload["labels"]), cfg
