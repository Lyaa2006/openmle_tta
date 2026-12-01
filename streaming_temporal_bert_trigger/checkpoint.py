"""Portable model checkpoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from .config import StreamingTemporalBERTConfig
from .model import StreamingTemporalBERTTrigger


CHECKPOINT_VERSION = 1


def save_checkpoint(model: StreamingTemporalBERTTrigger, path: str | Path,
                    *, metadata: Mapping[str, Any] | None = None) -> None:
    """Save architecture, state dict, and optional caller metadata."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": CHECKPOINT_VERSION, "config": model.config.to_dict(),
                "state_dict": model.state_dict(), "metadata": dict(metadata or {})}, destination)


def load_checkpoint(path: str | Path, *, device: torch.device | str = "cpu") -> tuple[StreamingTemporalBERTTrigger, dict[str, Any]]:
    """Load a checkpoint created by :func:`save_checkpoint`."""
    try:
        payload = torch.load(Path(path), map_location=device, weights_only=False)
    except TypeError:  # PyTorch < 2.0
        payload = torch.load(Path(path), map_location=device)
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError("unsupported Streaming Temporal BERT checkpoint version")
    model = StreamingTemporalBERTTrigger(StreamingTemporalBERTConfig.from_dict(payload["config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    return model, dict(payload.get("metadata", {}))
