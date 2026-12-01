"""Causal feature construction for revealed forecast-label feedback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping, Sequence

import torch

from .config import StreamingTemporalBERTConfig
from .statistics_features import StatisticFeatureAdapter


@dataclass(frozen=True)
class FeedbackRecord:
    """One already-revealed target observation.

    ``timestamp`` is the target's observation time, in Unix seconds or a
    timezone-aware/naive ``datetime`` (naive values are interpreted as UTC).
    Missing target/prediction values are represented as ``None`` and are
    retained through explicit feature masks rather than silently discarded.
    """

    timestamp: int | float | datetime
    horizon: float
    label_delay: float
    target: float | None
    prediction: float | None
    external_events: Sequence[float | None] | None = None


@dataclass(frozen=True)
class TriggerExample:
    """Pre-generated supervised example for the batch training interface."""

    records: Sequence[FeedbackRecord]
    label: float
    global_state: Mapping[str, float] | None = None
    statistics: object | None = None
    deployment_id: int = 0
    sample_weight: float = 1.0


class TriggerFeatureBuilder:
    """Turns causal records into fixed-size, left-padded model tensors.

    Base feedback columns are residual, target, prediction, normalized
    horizon/delay, hour and weekday sin/cos, log time delta, an observation
    indicator, and three missing-value indicators.  Remaining columns are
    optional external-event values (zero-filled when unavailable).  The
    separate boolean mask tells the encoder which token slots are real.
    """

    BASE_FEATURE_DIM = 14

    def __init__(self, config: StreamingTemporalBERTConfig, *, value_scale: float = 100.0,
                 delay_scale: float = 24.0, horizon_scale: float = 24.0,
                 statistics_adapter: StatisticFeatureAdapter | None = None) -> None:
        if value_scale <= 0 or delay_scale <= 0 or horizon_scale <= 0:
            raise ValueError("feature scales must be positive")
        self.config = config
        self.value_scale = float(value_scale)
        self.delay_scale = float(delay_scale)
        self.horizon_scale = float(horizon_scale)
        self.statistics_adapter = statistics_adapter or StatisticFeatureAdapter()
        self.statistics_adapter.validate_config(config)

    @staticmethod
    def _timestamp_seconds(value: int | float | datetime) -> float:
        if isinstance(value, datetime):
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            return float(value.timestamp())
        return float(value)

    def _record_features(self, record: FeedbackRecord, previous_timestamp: float | None) -> tuple[list[float], float]:
        timestamp = self._timestamp_seconds(record.timestamp)
        dt = 0.0 if previous_timestamp is None else max(0.0, timestamp - previous_timestamp)
        target_missing = record.target is None
        prediction_missing = record.prediction is None
        target = 0.0 if target_missing else float(record.target)
        prediction = 0.0 if prediction_missing else float(record.prediction)
        residual_missing = target_missing or prediction_missing
        residual = 0.0 if residual_missing else target - prediction
        hour = (timestamp / 3600.0) % 24.0
        weekday = (timestamp / 86400.0 + 3.0) % 7.0  # Unix epoch was Thursday.
        pi = torch.pi
        values = [
            residual / self.value_scale,
            target / self.value_scale,
            prediction / self.value_scale,
            float(record.horizon) / self.horizon_scale,
            float(record.label_delay) / self.delay_scale,
            float(torch.sin(torch.tensor(2.0 * pi * hour / 24.0))),
            float(torch.cos(torch.tensor(2.0 * pi * hour / 24.0))),
            float(torch.sin(torch.tensor(2.0 * pi * weekday / 7.0))),
            float(torch.cos(torch.tensor(2.0 * pi * weekday / 7.0))),
            float(torch.log1p(torch.tensor(dt / 3600.0))),
            1.0,
            float(target_missing),
            float(prediction_missing),
            float(residual_missing),
        ]
        events = list(record.external_events or ())
        event_width = self.config.feedback_feature_dim - self.BASE_FEATURE_DIM
        values.extend(0.0 if x is None else float(x) for x in events[:event_width])
        values.extend([0.0] * max(0, event_width - len(events)))
        return values, timestamp

    def feedback_tensors(self, records: Sequence[FeedbackRecord], *, device: torch.device | str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``[1, 1024, F]`` values and a ``[1, 1024]`` validity mask.

        The newest records occupy the rightmost slots, so positional semantics
        remain stable as a stream grows.
        """
        kept = list(records)[-self.config.max_feedback_tokens:]
        rows: list[list[float]] = []
        previous_timestamp: float | None = None
        for record in kept:
            row, previous_timestamp = self._record_features(record, previous_timestamp)
            rows.append(row)
        values = torch.zeros((1, self.config.max_feedback_tokens, self.config.feedback_feature_dim), dtype=torch.float32, device=device)
        mask = torch.zeros((1, self.config.max_feedback_tokens), dtype=torch.bool, device=device)
        if rows:
            n = len(rows)
            values[0, -n:] = torch.tensor(rows, dtype=torch.float32, device=device)
            mask[0, -n:] = True
        return values, mask

    def global_tensors(self, records: Sequence[FeedbackRecord], global_state: Mapping[str, float] | None = None,
                       *, device: torch.device | str | None = None) -> torch.Tensor:
        """Build one stream-state token, separate from error statistics.

        It contains stream coverage, newest horizon/delay, current missingness,
        calendar phase, and any caller state. Error and spatial diagnostics
        enter through dedicated statistics tokens instead.
        """
        kept = list(records)[-self.config.max_feedback_tokens:]
        out = torch.zeros((1, self.config.global_tokens, self.config.global_feature_dim), dtype=torch.float32, device=device)

        def stream_state(chunk: Sequence[FeedbackRecord]) -> list[float]:
            if not chunk:
                return [0.0] * self.config.global_feature_dim
            last_ts = self._timestamp_seconds(chunk[-1].timestamp)
            prior_ts = self._timestamp_seconds(chunk[-2].timestamp) if len(chunk) > 1 else last_ts
            missing = float(chunk[-1].target is None or chunk[-1].prediction is None)
            values = [
                min(1.0, len(chunk) / self.config.max_feedback_tokens),
                float(chunk[-1].horizon) / self.horizon_scale,
                float(chunk[-1].label_delay) / self.delay_scale,
                missing,
                float(torch.sin(torch.tensor(2.0 * torch.pi * ((last_ts / 3600.0) % 24.0) / 24.0))),
                float(torch.cos(torch.tensor(2.0 * torch.pi * ((last_ts / 3600.0) % 24.0) / 24.0))),
                float(torch.log1p(torch.tensor(max(0.0, last_ts - prior_ts) / 3600.0))),
                0.0,
            ]
            return values[:self.config.global_feature_dim] + [0.0] * max(0, self.config.global_feature_dim - len(values))
        out[0, 0] = torch.tensor(stream_state(kept), dtype=torch.float32, device=device)
        if global_state:
            supplied = [float(global_state[key]) for key in sorted(global_state)[:self.config.global_feature_dim]]
            out[0, 0, :len(supplied)] = torch.tensor(supplied, dtype=torch.float32, device=device)
        return out

    def build(self, records: Sequence[FeedbackRecord], global_state: Mapping[str, float] | None = None,
              *, statistics: object | None = None, deployment_id: int = 0,
              device: torch.device | str | None = None) -> dict[str, torch.Tensor]:
        values, mask = self.feedback_tensors(records, device=device)
        statistics_values, statistics_mask = self.statistics_adapter.encode(statistics, device=device)
        return {"feedback_values": values, "feedback_mask": mask,
                "global_state": self.global_tensors(records, global_state, device=device),
                "statistics_values": statistics_values, "statistics_mask": statistics_mask,
                "deployment_id": torch.tensor([deployment_id], dtype=torch.long, device=device)}
