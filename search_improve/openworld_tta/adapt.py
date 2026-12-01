"""Planner → retrieval → structured-data Adapt path.

An Adapt action never edits a forecast directly.  It produces a typed,
timestamped candidate data artifact.  A caller may generate a shadow forecast
from that artifact, then submit the frozen base/candidate predictions to the
FeatureBank after the target label is revealed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from typing import Any, Mapping, Protocol, Sequence


UTC = timezone.utc


class PlannerClient(Protocol):
    def complete_json(self, *, system: str, user: str, max_tokens: int = 512) -> dict[str, Any]: ...


@dataclass(frozen=True)
class StructuredRecord:
    tool: str
    source_url: str
    published_at: datetime
    available_at: datetime
    observed_at: datetime
    fields: Mapping[str, Any]

    def __post_init__(self) -> None:
        for value in (self.published_at, self.available_at, self.observed_at):
            if value.tzinfo is None:
                raise ValueError("structured records require timezone-aware timestamps")


class StructuredDataTool(Protocol):
    name: str

    def fetch(self, *, query: str, inputs: Mapping[str, Any], as_of: datetime) -> Sequence[StructuredRecord]: ...


@dataclass(frozen=True)
class AdaptAction:
    tool: str
    query: str
    inputs: Mapping[str, Any]
    expected_fields: tuple[str, ...]
    feature_sets: tuple[tuple[str, ...], ...]
    purpose: str


@dataclass(frozen=True)
class AdaptPlan:
    goal: str
    actions: tuple[AdaptAction, ...]


@dataclass(frozen=True)
class AdaptCandidate:
    candidate_id: str
    plan: AdaptPlan
    records: tuple[StructuredRecord, ...]
    audit: Mapping[str, Any]


def planner_prompt(*, task_id: str, series_id: str, issued_at: datetime, horizon: int,
                   diagnostics: Mapping[str, Any], tools: Sequence[str], max_actions: int = 2,
                   tool_contracts: Mapping[str, Any] | None = None) -> tuple[str, str]:
    system = (
        "You are the planner in a causal time-series Adapt pipeline. Return one JSON object only. "
        "Plan retrieval; never propose a prediction adjustment. Select only listed structured-data tools. "
        "Each action needs tool, query, inputs, expected_fields, feature_sets, and purpose. "
        "feature_sets is a bounded list of candidate numeric field groups to evaluate; select only expected fields. "
        "Sources must have data available no later than issue time."
    )
    user = {
        "task_id": task_id, "series_id": series_id, "forecast_issue_time": issued_at.astimezone(UTC).isoformat(),
        "horizon_steps": horizon, "diagnostics": dict(diagnostics), "available_tools": list(tools),
        "tool_contracts": dict(tool_contracts or {}),
        "max_actions": max_actions,
        "output_schema": {"status": "plan|no_candidate", "goal": "string", "actions": [{
            "tool": "one available tool", "query": "string", "inputs": {}, "expected_fields": ["field"],
            "feature_sets": [["field"]], "purpose": "string",
        }]},
    }
    return system, json.dumps(user, ensure_ascii=False, separators=(",", ":"))


def validate_plan(value: Mapping[str, Any], *, tools: Sequence[str], max_actions: int = 2) -> AdaptPlan | None:
    if value.get("status") != "plan":
        return None
    actions = value.get("actions")
    if not isinstance(actions, list) or not actions or len(actions) > max_actions:
        return None
    allowed, parsed = set(tools), []
    for action in actions:
        if not isinstance(action, Mapping):
            return None
        tool, query = action.get("tool"), action.get("query")
        inputs, fields, feature_sets, purpose = (action.get("inputs", {}), action.get("expected_fields", []),
                                                 action.get("feature_sets", []), action.get("purpose", ""))
        if not isinstance(tool, str) or tool not in allowed or not isinstance(query, str) or not query.strip() or len(query) > 256:
            return None
        if not isinstance(inputs, Mapping) or not isinstance(fields, list) or not all(isinstance(item, str) and item for item in fields):
            return None
        # A feature set is an atomic admission unit for the feature bank.  Keep
        # it compact here as well as in the event runner: otherwise one planner
        # action can silently circumvent the sparse-admission budget by putting
        # every returned field into a single set.
        if not isinstance(feature_sets, list) or len(feature_sets) > 6:
            return None
        parsed_sets = []
        for feature_set in feature_sets:
            if (not isinstance(feature_set, list) or not feature_set or len(feature_set) > 6
                    or not all(isinstance(item, str) and item in fields for item in feature_set)):
                return None
            parsed_sets.append(tuple(dict.fromkeys(feature_set)))
        if not isinstance(purpose, str) or not purpose.strip():
            return None
        parsed.append(AdaptAction(tool=tool, query=query.strip(), inputs=dict(inputs), expected_fields=tuple(fields),
                                  feature_sets=tuple(parsed_sets), purpose=purpose.strip()))
    return AdaptPlan(goal=str(value.get("goal") or "retrieve causal exogenous data"), actions=tuple(parsed))


class PlannerRetrievalAdapt:
    """The only adapt executor.  FeatureBank remains the downstream gate."""

    def __init__(self, *, planner: PlannerClient, tools: Sequence[StructuredDataTool], max_actions: int = 2,
                 strict_temporal_metadata: bool = False) -> None:
        self.planner, self.tools, self.max_actions = planner, {tool.name: tool for tool in tools}, max_actions
        self.strict_temporal_metadata = strict_temporal_metadata
        self.last_audit: dict[str, Any] = {}
        if not self.tools:
            raise ValueError("adapt requires at least one structured data tool")

    @staticmethod
    def _serializable(record: StructuredRecord) -> dict[str, Any]:
        return {"tool": record.tool, "source_url": record.source_url, "published_at": record.published_at.isoformat(),
                "available_at": record.available_at.isoformat(), "observed_at": record.observed_at.isoformat(),
                "fields": dict(record.fields)}

    def _temporal_reason(self, record: StructuredRecord, issued_at: datetime) -> str | None:
        """Return a rejection reason for a record that cannot be causal at ``issued_at``.

        In strict mode, tools must identify whether a row is an observation,
        forecast, calendar item, or source-catalog entry.  Forecast rows use
        ``observed_at`` for the model run/analysis time and carry their target
        timestamp in the timezone-aware ``fields['valid_at']`` value.  This
        prevents a tool from relabelling a realised future observation as a
        forecast merely by setting an earlier ``available_at``.
        """
        if record.published_at > issued_at:
            return "published_after_issue"
        if record.available_at > issued_at:
            return "available_after_issue"
        if not self.strict_temporal_metadata:
            return None
        role = record.fields.get("temporal_role")
        basis = record.fields.get("availability_basis")
        if role not in {"observation", "forecast", "calendar", "catalog"}:
            return "missing_or_invalid_temporal_role"
        if not isinstance(basis, str) or not basis.strip():
            return "missing_availability_basis"
        if record.published_at > record.available_at:
            return "published_after_available"
        if role in {"observation", "forecast"} and record.observed_at > record.available_at:
            return "observed_after_available"
        if role == "observation" and record.observed_at > issued_at:
            return "future_observation"
        if role in {"forecast", "calendar"}:
            raw_valid_at = record.fields.get("valid_at")
            if not isinstance(raw_valid_at, str):
                return "missing_valid_at"
            try:
                valid_at = datetime.fromisoformat(raw_valid_at.replace("Z", "+00:00"))
            except ValueError:
                return "invalid_valid_at"
            if valid_at.tzinfo is None:
                return "naive_valid_at"
            if role == "forecast" and valid_at < record.observed_at:
                return "forecast_valid_before_run"
        return None

    def run(self, *, task_id: str, series_id: str, issued_at: datetime, horizon: int,
            diagnostics: Mapping[str, Any]) -> AdaptCandidate | None:
        if issued_at.tzinfo is None:
            raise ValueError("issued_at must be timezone-aware")
        contracts = {name: dict(getattr(tool, "planner_schema", {})) for name, tool in self.tools.items()}
        system, user = planner_prompt(task_id=task_id, series_id=series_id, issued_at=issued_at, horizon=horizon,
                                      diagnostics=diagnostics, tools=tuple(self.tools), max_actions=self.max_actions,
                                      tool_contracts=contracts)
        planner_output = self.planner.complete_json(system=system, user=user, max_tokens=1_500)
        plan = validate_plan(planner_output, tools=tuple(self.tools), max_actions=self.max_actions)
        if plan is None:
            self.last_audit = {"causal": False, "reason": "planner_output_failed_validation", "planner_output": planner_output}
            return None
        records: list[StructuredRecord] = []
        rejected: list[dict[str, Any]] = []
        for action in plan.actions:
            try:
                fetched = self.tools[action.tool].fetch(query=action.query, inputs=action.inputs, as_of=issued_at)
            except Exception as exc:
                # Retrieval is best-effort within a fixed event.  A transient
                # provider failure must produce an auditable keep path rather
                # than aborting the full chronological replay.
                rejected.append({"reason": "tool_fetch_failed", "tool": action.tool, "query": action.query,
                                 "error": type(exc).__name__ + ": " + str(exc)})
                continue
            for record in fetched:
                if record.tool != action.tool:
                    rejected.append({"reason": "tool_mismatch", "record": self._serializable(record)})
                    continue
                if not record.source_url.startswith("https://"):
                    rejected.append({"reason": "non_https_source", "record": self._serializable(record)})
                    continue
                missing = [field for field in action.expected_fields if field not in record.fields]
                if missing:
                    rejected.append({"reason": "missing_expected_fields", "missing_fields": missing,
                                     "record": self._serializable(record)})
                    continue
                temporal_reason = self._temporal_reason(record, issued_at)
                if temporal_reason is not None:
                    rejected.append({"reason": temporal_reason, "record": self._serializable(record)})
                    continue
                records.append(record)
        if not records:
            self.last_audit = {"causal": False, "reason": "no_causal_structured_records", "planner_output": planner_output,
                               "rejected_records": rejected}
            return None
        serializable = [self._serializable(row) for row in records]
        plan_audit = {"goal": plan.goal, "actions": [{"tool": action.tool, "query": action.query,
                      "inputs": dict(action.inputs), "expected_fields": list(action.expected_fields),
                      "feature_sets": [list(item) for item in action.feature_sets],
                      "purpose": action.purpose} for action in plan.actions]}
        candidate_id = "adapt-" + sha256(json.dumps({"plan": plan_audit, "records": serializable}, sort_keys=True).encode()).hexdigest()[:16]
        audit = {
            "records": serializable, "rejected_records": rejected, "causal": True,
            "strict_temporal_metadata": self.strict_temporal_metadata,
            "plan": plan_audit, "planner_output": planner_output,
        }
        self.last_audit = audit
        return AdaptCandidate(candidate_id=candidate_id, plan=plan, records=tuple(records), audit=audit)
