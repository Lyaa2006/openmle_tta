"""Reserved contract for later counterfactual-rollout supervision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from .features import TriggerExample


@dataclass(frozen=True)
class CounterfactualRolloutRequest:
    """A causally cut off request that a future rollout generator may consume."""

    cutoff_timestamp: float
    candidate_policy_ids: Sequence[str]
    horizon_steps: int


class CounterfactualRolloutSupervisor(Protocol):
    """Future extension point; implementations must never leak post-cutoff labels."""

    def make_examples(self, request: CounterfactualRolloutRequest) -> Sequence[TriggerExample]:
        """Produce labelled trigger examples from a causal rollout."""


def require_rollout_supervisor(_: CounterfactualRolloutSupervisor) -> None:
    """Marker used by future training code; no rollout implementation exists yet."""
    return None
