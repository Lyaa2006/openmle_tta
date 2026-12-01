"""Dynamic, label-revelation-driven inference buffer."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

from .features import FeedbackRecord, TriggerFeatureBuilder
from .model import StreamingTemporalBERTTrigger
from .statistics_features import StatisticFeatureAdapter


class StreamingFeedbackBuffer:
    """Bounded causal record store; append only after the label is revealed."""

    def __init__(self, capacity: int = 1024) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._records: deque[FeedbackRecord] = deque(maxlen=capacity)

    def append(self, record: FeedbackRecord) -> None:
        self._records.append(record)

    def extend(self, records: Sequence[FeedbackRecord]) -> None:
        for record in records:
            self.append(record)

    def snapshot(self) -> tuple[FeedbackRecord, ...]:
        return tuple(self._records)

    def __len__(self) -> int:
        return len(self._records)


@dataclass(frozen=True)
class StreamingDecision:
    probability: float
    trigger: bool
    observed_feedback: int


class StreamingTriggerEngine:
    """Inference-only facade. It does not modify model weights or call OpenMLE."""

    def __init__(self, model: StreamingTemporalBERTTrigger, builder: TriggerFeatureBuilder,
                 *, threshold: float = 0.5, device: torch.device | str | None = None,
                 deployment_id: int = 0, statistics_tool: object | None = None) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        if model.config != builder.config:
            raise ValueError("model and feature builder configs must match")
        self.model = model
        self.builder = builder
        self.threshold = float(threshold)
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        if not 0 <= deployment_id < model.config.deployment_vocab_size:
            raise ValueError("deployment_id is outside deployment_vocab_size")
        self.deployment_id = int(deployment_id)
        self.statistics_tool = statistics_tool
        self.buffer = StreamingFeedbackBuffer(model.config.max_feedback_tokens)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def infer(self, global_state: Mapping[str, float] | None = None, *, statistics: object | None = None,
              statistics_window: object | None = None) -> StreamingDecision:
        """Infer from supplied statistics or compute them from a FeedbackWindow.

        ``statistics_window`` is intentionally explicit: the raw token stream
        may be one token per revealed cell, while spatial statistics require a
        caller-defined [time, node] revealed window.
        """
        if statistics is not None and statistics_window is not None:
            raise ValueError("supply either statistics or statistics_window, not both")
        if statistics_window is not None:
            if self.statistics_tool is None:
                raise ValueError("statistics_window requires a statistics_tool")
            statistics = self.statistics_tool.analyze(statistics_window)
        inputs = self.builder.build(self.buffer.snapshot(), global_state, statistics=statistics,
                                    deployment_id=self.deployment_id, device=self.device)
        output = self.model(**inputs)
        probability = float(output.probability.item())
        return StreamingDecision(probability=probability, trigger=probability >= self.threshold,
                                 observed_feedback=len(self.buffer))

    def observe_and_infer(self, record: FeedbackRecord, global_state: Mapping[str, float] | None = None,
                          *, statistics: object | None = None, statistics_window: object | None = None) -> StreamingDecision:
        """Append one newly revealed label and rerun inference with fixed weights."""
        self.buffer.append(record)
        return self.infer(global_state, statistics=statistics, statistics_window=statistics_window)

    def set_deployment(self, deployment_id: int, *, clear_feedback: bool = True) -> None:
        """Declare a new forecasting model version; clear incomparable feedback by default."""
        if not 0 <= deployment_id < self.model.config.deployment_vocab_size:
            raise ValueError("deployment_id is outside deployment_vocab_size")
        self.deployment_id = int(deployment_id)
        if clear_feedback:
            self.buffer = StreamingFeedbackBuffer(self.model.config.max_feedback_tokens)
