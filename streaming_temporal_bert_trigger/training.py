"""Batch-supervision API. No real data generation or training run is included."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn
from torch.utils.data import Dataset

from .features import TriggerExample, TriggerFeatureBuilder
from .model import StreamingTemporalBERTTrigger


class TriggerDataset(Dataset[TriggerExample]):
    def __init__(self, examples: Iterable[TriggerExample]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> TriggerExample:
        return self.examples[index]


def collate_trigger_examples(examples: list[TriggerExample], builder: TriggerFeatureBuilder) -> dict[str, torch.Tensor]:
    if not examples:
        raise ValueError("cannot collate an empty batch")
    per_example = [builder.build(item.records, item.global_state, statistics=item.statistics,
                                 deployment_id=item.deployment_id) for item in examples]
    batch = {key: torch.cat([item[key] for item in per_example], dim=0) for key in per_example[0]}
    batch["labels"] = torch.tensor([item.label for item in examples], dtype=torch.float32)
    batch["sample_weight"] = torch.tensor([item.sample_weight for item in examples], dtype=torch.float32)
    return batch


@dataclass
class TriggerTrainer:
    """One-epoch binary-classification step; the caller owns the data loader."""

    model: StreamingTemporalBERTTrigger
    optimizer: torch.optim.Optimizer
    pos_weight: float | None = None
    grad_clip_norm: float | None = 1.0

    def train_epoch(self, batches: Iterable[dict[str, torch.Tensor]], *, device: torch.device | str | None = None) -> dict[str, float]:
        run_device = torch.device(device) if device is not None else next(self.model.parameters()).device
        self.model.train()
        loss_sum = 0.0
        count = 0
        pos_weight = None if self.pos_weight is None else torch.tensor(self.pos_weight, device=run_device)
        for raw in batches:
            batch = {key: value.to(run_device) for key, value in raw.items()}
            logits = self.model(batch["feedback_values"], batch["feedback_mask"], batch["global_state"],
                                batch["statistics_values"], batch["statistics_mask"], batch["deployment_id"],
                                return_dict=False)
            loss_each = nn.functional.binary_cross_entropy_with_logits(logits, batch["labels"], reduction="none", pos_weight=pos_weight)
            loss = (loss_each * batch["sample_weight"]).sum() / batch["sample_weight"].sum().clamp_min(1.0)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.grad_clip_norm is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()
            loss_sum += float(loss.detach()) * len(batch["labels"])
            count += len(batch["labels"])
        if not count:
            raise ValueError("train_epoch received no batches")
        return {"loss": loss_sum / count, "examples": float(count)}
