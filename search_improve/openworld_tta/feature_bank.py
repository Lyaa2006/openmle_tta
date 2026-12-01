"""Causal, feedback-gated feature-bank state for online forecasting.

The bank stores *feature policies*, not per-target feature values.  A policy is
only updated after the relevant label is revealed and can therefore affect only
subsequent forecasts.  Callers are responsible for producing all candidate
predictions at forecast issue time and for retaining them in an immutable
forecast ledger until feedback arrives.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np


_STATES = {"candidate", "trial", "active", "disabled"}


@dataclass(frozen=True)
class FeatureBankConfig:
    """Conservative online acceptance controls for one candidate feature."""

    scope: str = "global"
    min_feedback: int = 20
    min_distinct_series: int = 5
    min_relative_mae_gain: float = 0.01
    max_feedback_history: int = 128
    active_ttl_events: int = 28
    cooldown_events: int = 14

    def __post_init__(self) -> None:
        if self.scope not in {"global", "series_horizon"}:
            raise ValueError("feature-bank scope must be 'global' or 'series_horizon'")
        if self.min_feedback < 1 or self.max_feedback_history < self.min_feedback:
            raise ValueError("feature-bank history must be at least min_feedback and both positive")
        if self.min_distinct_series < 1:
            raise ValueError("min_distinct_series must be positive")
        if self.min_relative_mae_gain < 0.0:
            raise ValueError("min_relative_mae_gain must be non-negative")
        if self.active_ttl_events < 1 or self.cooldown_events < 0:
            raise ValueError("feature-bank TTL/cooldown must be non-negative (TTL positive)")


@dataclass
class FeatureBankEntry:
    """An auditable feature policy entry (global by default)."""

    series_id: str
    horizon_index: int
    candidate_id: str
    state: str = "candidate"
    samples: deque[dict[str, float]] = field(default_factory=deque)
    activated_at: int | None = None
    expires_at: int | None = None
    cooldown_until: int | None = None
    last_reason: str = "awaiting causal feedback"

    def summary(self) -> dict[str, Any]:
        rows = list(self.samples)
        if rows:
            base_mae = float(np.mean([row["base_abs_error"] for row in rows]))
            candidate_mae = float(np.mean([row["candidate_abs_error"] for row in rows]))
            base_mse = float(np.mean([row["base_squared_error"] for row in rows]))
            candidate_mse = float(np.mean([row["candidate_squared_error"] for row in rows]))
        else:
            base_mae = candidate_mae = base_mse = candidate_mse = None
        relative_gain = (
            (base_mae - candidate_mae) / max(base_mae, 1e-12)
            if base_mae is not None and candidate_mae is not None
            else None
        )
        return {
            "scope": "global" if self.series_id == "global" else "series_horizon",
            "series_id": self.series_id,
            "horizon_index": self.horizon_index,
            "candidate_id": self.candidate_id,
            "state": self.state,
            "sample_count": len(rows),
            "distinct_series_count": len({str(row.get("source_series_id", self.series_id)) for row in rows}),
            "distinct_horizon_count": len({int(row.get("source_horizon_index", self.horizon_index)) for row in rows}),
            "base_mae": base_mae,
            "candidate_mae": candidate_mae,
            "base_mse": base_mse,
            "candidate_mse": candidate_mse,
            "relative_mae_gain": relative_gain,
            "activated_at": self.activated_at,
            "expires_at": self.expires_at,
            "cooldown_until": self.cooldown_until,
            "last_reason": self.last_reason,
        }


class FeatureBank:
    """Store feedback-proven candidate policies without coupling to a trigger.

    `record_feedback` accepts only predictions frozen at forecast issue time.
    `selected_candidate` is queried only while producing a later forecast.
    This separates anomaly routing from feature-policy acceptance.
    """

    def __init__(self, config: FeatureBankConfig | None = None) -> None:
        self.config = config or FeatureBankConfig()
        self._entries: dict[tuple[str, int, str], FeatureBankEntry] = {}
        self._transition_log: list[dict[str, Any]] = []
        # Structured Adapt artifacts are registered before they generate a
        # shadow forecast.  Keeping this provenance beside the gate makes the
        # candidate id meaningful after a process restart, while the bank
        # still requires revealed-label feedback before activation.
        self._candidate_artifacts: dict[str, dict[str, Any]] = {}
        self._event_evidence: dict[str, list[dict[str, Any]]] = {}

    def register_candidate(self, candidate_id: str, artifact: Mapping[str, Any]) -> None:
        """Persist immutable provenance for a candidate feature policy.

        Registration does not activate a policy and does not count as
        feedback.  Callers must still freeze base/candidate predictions and
        invoke :meth:`record_feedback` after the label is revealed.
        """
        key = str(candidate_id).strip()
        if not key:
            raise ValueError("candidate_id must be non-empty")
        copied = dict(artifact)
        previous = self._candidate_artifacts.get(key)
        if previous is not None and previous != copied:
            raise ValueError(f"candidate artifact changed after registration: {key}")
        self._candidate_artifacts[key] = copied

    def record_event_evidence(
        self,
        *,
        candidate_id: str,
        event_clock: int,
        search_metrics: Mapping[str, float],
        confirmation_metrics: Mapping[str, float],
        accepted: bool,
        reason: str,
        expires_at: int | None = None,
    ) -> None:
        """Store sparse causal replay evidence without per-issue shadows.

        ``search_metrics`` and ``confirmation_metrics`` are paired aggregate
        losses from origins whose labels were fully revealed before this event.
        An accepted record can serve immediately in the following stage.
        """
        key = str(candidate_id)
        if key not in self._candidate_artifacts:
            raise ValueError("register the candidate artifact before event evidence")
        row = {"event_clock": int(event_clock), "search_metrics": {str(k): float(v) for k, v in search_metrics.items()},
               "confirmation_metrics": {str(k): float(v) for k, v in confirmation_metrics.items()},
               "accepted": bool(accepted), "reason": str(reason),
               "expires_at": None if expires_at is None else int(expires_at)}
        rows = self._event_evidence.setdefault(key, [])
        if rows and int(rows[-1]["event_clock"]) >= int(event_clock):
            raise ValueError("event evidence must be appended in chronological order")
        rows.append(row)

    def selected_event_candidate(self, *, candidate_ids: Iterable[str], event_clock: int) -> str | None:
        """Return the latest event-approved candidate that remains in scope."""
        eligible = []
        for candidate_id in candidate_ids:
            rows = self._event_evidence.get(str(candidate_id), [])
            if not rows:
                continue
            row = rows[-1]
            if not row["accepted"]:
                continue
            expires = row.get("expires_at")
            if expires is not None and int(event_clock) > int(expires):
                continue
            eligible.append((int(row["event_clock"]), str(candidate_id)))
        return max(eligible)[1] if eligible else None

    @staticmethod
    def _key(series_id: str, horizon_index: int, candidate_id: str) -> tuple[str, int, str]:
        return str(series_id), int(horizon_index), str(candidate_id)

    def _scope_key(self, series_id: str, horizon_index: int, candidate_id: str) -> tuple[str, int, str]:
        if self.config.scope == "global":
            return self._key("global", -1, candidate_id)
        return self._key(series_id, horizon_index, candidate_id)

    def _entry(self, series_id: str, horizon_index: int, candidate_id: str) -> FeatureBankEntry:
        key = self._scope_key(series_id, horizon_index, candidate_id)
        if key not in self._entries:
            self._entries[key] = FeatureBankEntry(*key, samples=deque(maxlen=self.config.max_feedback_history))
        return self._entries[key]

    def _transition(self, entry: FeatureBankEntry, state: str, *, event_clock: int, reason: str) -> None:
        if state not in _STATES:
            raise ValueError(f"unknown feature-bank state {state!r}")
        if entry.state == state and entry.last_reason == reason:
            return
        old_state = entry.state
        entry.state, entry.last_reason = state, reason
        if state == "active":
            entry.activated_at = int(event_clock)
            entry.expires_at = int(event_clock) + self.config.active_ttl_events
            entry.cooldown_until = None
        elif state == "disabled":
            entry.cooldown_until = int(event_clock) + self.config.cooldown_events
            entry.expires_at = None
        self._transition_log.append({
            "series_id": entry.series_id,
            "horizon_index": entry.horizon_index,
            "candidate_id": entry.candidate_id,
            "from": old_state,
            "to": state,
            "event_clock": int(event_clock),
            "reason": reason,
        })

    def record_feedback(
        self,
        *,
        series_id: str,
        horizon_index: int,
        candidate_id: str,
        base_prediction: float,
        candidate_prediction: float,
        target: float,
        observed_clock: int,
    ) -> FeatureBankEntry:
        """Update one policy from a label revealed after its frozen forecast."""
        values = (base_prediction, candidate_prediction, target)
        if not all(np.isfinite(float(value)) for value in values):
            raise ValueError("feature-bank feedback requires finite frozen predictions and observed target")
        entry = self._entry(series_id, horizon_index, candidate_id)
        base_error = float(base_prediction) - float(target)
        candidate_error = float(candidate_prediction) - float(target)
        entry.samples.append({
            "base_abs_error": abs(base_error),
            "candidate_abs_error": abs(candidate_error),
            "base_squared_error": base_error * base_error,
            "candidate_squared_error": candidate_error * candidate_error,
            "observed_clock": float(observed_clock),
            "source_series_id": str(series_id),
            "source_horizon_index": int(horizon_index),
        })
        self._reassess(entry, observed_clock=int(observed_clock))
        return entry

    def _reassess(self, entry: FeatureBankEntry, *, observed_clock: int) -> None:
        if entry.state == "disabled" and entry.cooldown_until is not None and observed_clock < entry.cooldown_until:
            return
        if entry.state == "disabled":
            self._transition(entry, "candidate", event_clock=observed_clock, reason="cooldown elapsed; collecting new feedback")
        if len(entry.samples) < self.config.min_feedback:
            if entry.state != "active":
                self._transition(entry, "trial", event_clock=observed_clock, reason="collecting causal trial feedback")
            return
        summary = entry.summary()
        gain = float(summary["relative_mae_gain"])
        mse_ok = float(summary["candidate_mse"]) <= float(summary["base_mse"])
        support_ok = int(summary["distinct_series_count"]) >= self.config.min_distinct_series
        if not support_ok:
            # Cross-series coverage is an admission requirement.  Once a
            # global policy is active, a rolling window must not demote it
            # solely because older stores aged out; fresh poor evidence below
            # still triggers the MAE/MSE rejection below once support returns.
            if entry.state != "active":
                self._transition(
                    entry,
                    "trial",
                    event_clock=observed_clock,
                    reason="insufficient distinct-series support for feature-bank activation",
                )
            return
        if gain >= self.config.min_relative_mae_gain and mse_ok:
            self._transition(
                entry,
                "active",
                event_clock=observed_clock,
                reason="causal feedback improves MAE without MSE regression",
            )
        else:
            reason = "MSE regressed on causal feedback" if not mse_ok else "MAE gain below feature-bank threshold"
            self._transition(entry, "disabled", event_clock=observed_clock, reason=reason)

    def selected_candidate(
        self,
        *, series_id: str, horizon_index: int, candidate_ids: Iterable[str], event_clock: int | None,
    ) -> str | None:
        """Return the strongest active candidate allowed for a new forecast.

        ``event_clock=None`` is reserved for a policy frozen after public
        validation and evaluated once on a held-out test set.  Online callers
        must pass their causal clock so normal TTL revalidation remains active.
        """
        active: list[FeatureBankEntry] = []
        for candidate_id in candidate_ids:
            entry = self._entries.get(self._scope_key(series_id, horizon_index, candidate_id))
            if entry is None or entry.state != "active":
                continue
            if event_clock is not None and entry.expires_at is not None and int(event_clock) > entry.expires_at:
                self._transition(entry, "candidate", event_clock=event_clock, reason="active TTL expired; revalidation required")
                continue
            active.append(entry)
        if not active:
            return None
        return max(
            active,
            key=lambda entry: float(entry.summary()["relative_mae_gain"] or float("-inf")),
        ).candidate_id

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema_version": "openmle.feature_bank.v1",
            "config": asdict(self.config),
            "entries": [
                {**entry.summary(), "feedback_records": list(entry.samples)}
                for entry in sorted(
                    self._entries.values(), key=lambda item: (item.series_id, item.horizon_index, item.candidate_id),
                )
            ],
            "transitions": list(self._transition_log),
            "candidate_artifacts": {
                candidate_id: dict(artifact)
                for candidate_id, artifact in sorted(self._candidate_artifacts.items())
            },
            "event_evidence": {candidate_id: [dict(row) for row in rows]
                               for candidate_id, rows in sorted(self._event_evidence.items())},
        }

    @classmethod
    def from_snapshot(
        cls, snapshot: Mapping[str, Any], *, config: FeatureBankConfig | None = None,
    ) -> "FeatureBank":
        """Restore durable bank state; feedback records remain auditable."""
        if snapshot.get("schema_version") != "openmle.feature_bank.v1":
            raise ValueError("unsupported feature-bank snapshot")
        bank = cls(config or FeatureBankConfig(**dict(snapshot.get("config") or {})))
        entries = snapshot.get("entries", [])
        if not isinstance(entries, list):
            raise ValueError("feature-bank entries must be a list")
        for raw in entries:
            if not isinstance(raw, Mapping) or str(raw.get("state")) not in _STATES:
                raise ValueError("invalid feature-bank entry")
            entry = FeatureBankEntry(
                series_id=str(raw["series_id"]),
                horizon_index=int(raw["horizon_index"]),
                candidate_id=str(raw["candidate_id"]),
                state=str(raw["state"]),
                samples=deque(
                    (dict(item) for item in raw.get("feedback_records", []) if isinstance(item, Mapping)),
                    maxlen=bank.config.max_feedback_history,
                ),
                activated_at=raw.get("activated_at"),
                expires_at=raw.get("expires_at"),
                cooldown_until=raw.get("cooldown_until"),
                last_reason=str(raw.get("last_reason", "restored feature-bank state")),
            )
            bank._entries[bank._scope_key(entry.series_id, entry.horizon_index, entry.candidate_id)] = entry
        transitions = snapshot.get("transitions", [])
        bank._transition_log = [dict(item) for item in transitions if isinstance(item, Mapping)]
        artifacts = snapshot.get("candidate_artifacts", {})
        if not isinstance(artifacts, Mapping):
            raise ValueError("feature-bank candidate_artifacts must be a mapping")
        for candidate_id, artifact in artifacts.items():
            if not isinstance(artifact, Mapping):
                raise ValueError("invalid feature-bank candidate artifact")
            bank.register_candidate(str(candidate_id), artifact)
        evidence = snapshot.get("event_evidence", {})
        if not isinstance(evidence, Mapping):
            raise ValueError("feature-bank event_evidence must be a mapping")
        for candidate_id, rows in evidence.items():
            if str(candidate_id) not in bank._candidate_artifacts or not isinstance(rows, list):
                raise ValueError("invalid feature-bank event evidence")
            for row in rows:
                if not isinstance(row, Mapping):
                    raise ValueError("invalid feature-bank event evidence row")
                bank.record_event_evidence(candidate_id=str(candidate_id), event_clock=int(row["event_clock"]),
                    search_metrics=dict(row.get("search_metrics", {})), confirmation_metrics=dict(row.get("confirmation_metrics", {})),
                    accepted=bool(row.get("accepted")), reason=str(row.get("reason", "restored")), expires_at=row.get("expires_at"))
        return bank
