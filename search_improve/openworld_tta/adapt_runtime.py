"""Reusable planner -> retrieval -> structured-feature Adapt runtime.

This module supplies the executable half of :mod:`openworld_tta.adapt`.
It deliberately keeps domain knowledge in a registry of structured tools and
task metadata, rather than in a dataset-specific replay.  A planner may choose
only registered tools; each returned row carries source and availability times;
and a candidate is registered in the FeatureBank before any shadow prediction
is evaluated.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from urllib.error import URLError

from .adapt import AdaptCandidate, PlannerRetrievalAdapt, StructuredRecord
from .feature_bank import FeatureBank


UTC = timezone.utc


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamps must include a timezone")
    return parsed.astimezone(UTC)


def load_dotenv(path: Path) -> None:
    """Load a project env file without printing or overriding secrets."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() and key.strip() not in os.environ:
            os.environ[key.strip()] = value.strip().strip('"').strip("'")


def _read_json_with_retry(url: str, *, attempts: int = 3, wait_seconds: float = 5.0) -> Any:
    """Fetch a small HTTPS JSON payload with bounded retry and backoff."""
    if attempts < 1 or wait_seconds < 0:
        raise ValueError("attempts must be positive and wait_seconds non-negative")
    last_error: Exception | None = None
    for number in range(attempts):
        try:
            return json.loads(urlopen(url, timeout=30).read().decode("utf-8"))
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_error = exc
            if number + 1 < attempts:
                time.sleep(wait_seconds * (number + 1))
    raise RuntimeError("HTTPS JSON retrieval failed after " + str(attempts) + " attempts: " + str(last_error))


class DeepSeekPlanner:
    """OpenAI-compatible JSON planner used by every registered dataset."""

    def __init__(self, *, api_key: str, base_url: str, model: str) -> None:
        self.api_key, self.base_url, self.model = api_key, base_url.rstrip("/"), model

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "DeepSeekPlanner":
        if env_file is not None:
            load_dotenv(env_file)
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY is required for the Adapt planner")
        return cls(api_key=key, base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
                   model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"))

    def complete_json(self, *, system: str, user: str, max_tokens: int = 512) -> dict[str, Any]:
        payload = {"model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                   "max_tokens": int(max_tokens)}
        endpoint = self.base_url if self.base_url.endswith("/chat/completions") else self.base_url + "/chat/completions"
        request = Request(endpoint, data=json.dumps(payload).encode("utf-8"),
                          headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"})
        raw = urlopen(request, timeout=120).read().decode("utf-8")
        response = json.loads(raw)
        return json.loads(response["choices"][0]["message"]["content"])


def _valid_times(inputs: Mapping[str, Any], *, as_of: datetime, default_steps: int) -> list[datetime]:
    raw = inputs.get("valid_times")
    if isinstance(raw, list) and raw:
        return [parse_time(str(item)) for item in raw]
    step_seconds = int(inputs.get("step_seconds", 3600))
    steps = int(inputs.get("horizon_steps", default_steps))
    if steps < 1 or steps > 2048 or step_seconds < 1:
        raise ValueError("invalid Adapt horizon_steps or step_seconds")
    return [as_of + timedelta(seconds=step_seconds * index) for index in range(steps)]


class OpenMeteoPreviousRunsTool:
    """Retrieve timestamped, fixed-lead weather forecasts for any geography."""

    name = "open_meteo_previous_runs"
    endpoint = "https://previous-runs-api.open-meteo.com/v1/forecast"
    planner_schema = {
        "required_inputs": ["latitude", "longitude"],
        "numeric_fields": ["temperature_2m", "apparent_temperature", "relative_humidity_2m", "precipitation",
                           "rain", "snowfall", "wind_speed_10m", "wind_direction_10m", "cloud_cover", "weather_code"],
        "temporal_contract": "archived GFS values at a fixed 48-hour lead; valid_at is forecast target time",
    }

    def __init__(self, *, default_horizon_steps: int = 24, lead_hours: int = 48,
                 retry_attempts: int = 3, retry_wait_seconds: float = 5.0) -> None:
        self.default_horizon_steps, self.lead_hours = default_horizon_steps, lead_hours
        self.retry_attempts, self.retry_wait_seconds = retry_attempts, retry_wait_seconds

    def fetch(self, *, query: str, inputs: Mapping[str, Any], as_of: datetime) -> Sequence[StructuredRecord]:
        del query
        try:
            latitude, longitude = float(inputs["latitude"]), float(inputs["longitude"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("open_meteo_previous_runs requires numeric latitude and longitude") from exc
        valid = _valid_times(inputs, as_of=as_of, default_steps=self.default_horizon_steps)
        start, end = min(valid).date().isoformat(), max(valid).date().isoformat()
        supported = {"temperature_2m", "relative_humidity_2m", "precipitation", "rain", "snowfall",
                     "wind_speed_10m", "wind_direction_10m", "cloud_cover", "apparent_temperature", "weather_code"}
        requested_fields = inputs.get("hourly", [])
        fields = tuple(str(item) for item in requested_fields if str(item) in supported)
        if not fields:
            fields = tuple(sorted(supported))
        suffix = "_previous_day2" if self.lead_hours == 48 else "_previous_day1"
        requested = ",".join(field + suffix for field in fields)
        url = self.endpoint + "?" + urlencode({"latitude": latitude, "longitude": longitude,
            "start_date": start, "end_date": end, "hourly": requested, "models": "gfs_seamless", "timezone": "GMT"})
        payload = _read_json_with_retry(url, attempts=self.retry_attempts, wait_seconds=self.retry_wait_seconds)
        hourly = payload.get("hourly", {})
        timestamps = hourly.get("time", [])
        table = {parse_time(str(item) + "+00:00"): index for index, item in enumerate(timestamps)}
        records: list[StructuredRecord] = []
        for valid_at in valid:
            index = table.get(valid_at)
            if index is None:
                continue
            values = {field: hourly.get(field + suffix, [None] * len(timestamps))[index] for field in fields}
            if any(value is None for value in values.values()):
                continue
            available = valid_at - timedelta(hours=self.lead_hours)
            records.append(StructuredRecord(tool=self.name, source_url=url, published_at=available,
                available_at=available, observed_at=available, fields={**values, "time": valid_at.isoformat(),
                "timestamp": valid_at.isoformat(), "valid_at": valid_at.isoformat(),
                "temporal_role": "forecast", "availability_basis": "Open-Meteo archived GFS fixed lead " + str(self.lead_hours) + "h"}))
        return records


class CalendarTool:
    """Materialize known-future clock features for any timezone-aware task."""

    name = "calendar"
    planner_schema = {
        "numeric_fields": ["hour", "hour_of_day", "day_of_week", "is_weekend", "is_holiday", "day_of_year"],
        "temporal_contract": "deterministic features known before the forecast issue",
    }

    def __init__(self, *, default_horizon_steps: int = 24) -> None:
        self.default_horizon_steps = default_horizon_steps

    def fetch(self, *, query: str, inputs: Mapping[str, Any], as_of: datetime) -> Sequence[StructuredRecord]:
        del query
        valid = _valid_times(inputs, as_of=as_of, default_steps=self.default_horizon_steps)
        source = "https://www.timeanddate.com/calendar/"
        records = []
        for valid_at in valid:
            records.append(StructuredRecord(tool=self.name, source_url=source,
                published_at=datetime(2000, 1, 1, tzinfo=UTC), available_at=datetime(2000, 1, 1, tzinfo=UTC),
                observed_at=as_of, fields={"timestamp": valid_at.isoformat(), "time": valid_at.isoformat(),
                "valid_at": valid_at.isoformat(), "hour": valid_at.hour, "hour_of_day": valid_at.hour,
                "day_of_week": valid_at.weekday(), "is_weekend": int(valid_at.weekday() >= 5),
                "is_holiday": 0, "holiday_name": "", "day_of_year": valid_at.timetuple().tm_yday,
                "temporal_role": "calendar", "availability_basis": "deterministic civil calendar"}))
        return records


class JSONStructuredTool:
    """Generic HTTPS JSON adapter for a source declared in task configuration.

    It accepts only configured hosts.  The planner supplies a URL plus a
    record path and field map, allowing a new dataset to attach a numeric API
    without new Python code while preventing arbitrary local/network access.
    """

    name = "https_json"

    def __init__(self, allowed_hosts: Sequence[str], *, retry_attempts: int = 3, retry_wait_seconds: float = 5.0) -> None:
        self.allowed_hosts = frozenset(str(host).casefold() for host in allowed_hosts)
        self.retry_attempts, self.retry_wait_seconds = retry_attempts, retry_wait_seconds

    @staticmethod
    def _at(value: Any, path: str) -> Any:
        current = value
        for part in path.split("."):
            if isinstance(current, Mapping): current = current[part]
            elif isinstance(current, list): current = current[int(part)]
            else: raise KeyError(path)
        return current

    def fetch(self, *, query: str, inputs: Mapping[str, Any], as_of: datetime) -> Sequence[StructuredRecord]:
        del query
        url = str(inputs.get("url", ""))
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname is None or parsed.hostname.casefold() not in self.allowed_hosts:
            raise ValueError("https_json URL is not an allowlisted HTTPS source")
        field_map = inputs.get("field_map")
        if not isinstance(field_map, Mapping) or not field_map:
            raise ValueError("https_json requires a non-empty field_map")
        payload: Any = _read_json_with_retry(url, attempts=self.retry_attempts, wait_seconds=self.retry_wait_seconds)
        path = str(inputs.get("records_path", ""))
        rows = self._at(payload, path) if path else payload
        if not isinstance(rows, list): rows = [rows]
        role = str(inputs.get("temporal_role", "forecast"))
        published = parse_time(str(inputs["published_at"]))
        available = parse_time(str(inputs.get("available_at", inputs["published_at"])))
        observed = parse_time(str(inputs.get("observed_at", inputs["published_at"])))
        records = []
        for row in rows:
            fields = {str(name): self._at(row, str(field)) for name, field in field_map.items()}
            fields.update({"temporal_role": role, "availability_basis": str(inputs.get("availability_basis", "configured source contract"))})
            if role in {"forecast", "calendar"} and "valid_at" not in fields:
                raise ValueError("forecast/calendar JSON records require a valid_at field")
            records.append(StructuredRecord(tool=self.name, source_url=url, published_at=published,
                available_at=available, observed_at=observed, fields=fields))
        return records


def builtin_tools(config: Mapping[str, Any], *, horizon_steps: int) -> list[Any]:
    """Build the reusable registry; datasets add hosts and metadata in JSON."""
    names = set(config.get("enabled_tools", ["open_meteo_previous_runs", "calendar"]))
    tools: list[Any] = []
    if "open_meteo_previous_runs" in names:
        tools.append(OpenMeteoPreviousRunsTool(default_horizon_steps=horizon_steps,
            retry_attempts=int(config.get("retry_attempts", 3)), retry_wait_seconds=float(config.get("retry_wait_seconds", 5))))
    if "calendar" in names:
        tools.append(CalendarTool(default_horizon_steps=horizon_steps))
    if "https_json" in names:
        tools.append(JSONStructuredTool(config.get("https_json_allowed_hosts", []),
            retry_attempts=int(config.get("retry_attempts", 3)), retry_wait_seconds=float(config.get("retry_wait_seconds", 5))))
    if not tools:
        raise ValueError("Adapt tool registry is empty")
    return tools


@dataclass(frozen=True)
class FeaturePolicy:
    """Model-independent, executable selection of structured numeric fields."""

    policy_id: str
    fields_by_tool: Mapping[str, tuple[str, ...]]


_STRUCTURAL_FIELDS = frozenset(("time", "timestamp", "valid_at", "temporal_role", "availability_basis", "holiday_name"))


def compile_feature_policies(candidate: AdaptCandidate, *, max_policies: int = 8,
                             max_fields_per_policy: int = 6) -> list[FeaturePolicy]:
    """Compile planner field groups against actual typed tool output.

    No source or field name is embedded here.  The compiler discards metadata,
    rejects fields that did not materialize as finite numeric values, and uses
    planner-proposed groups.  For older plans without ``feature_sets`` it
    falls back to a bounded singleton-plus-full-group search.
    """
    if max_policies < 1 or max_fields_per_policy < 1:
        raise ValueError("max_policies and max_fields_per_policy must be positive")
    numeric: dict[str, set[str]] = {}
    for record in candidate.records:
        for field, value in record.fields.items():
            if field in _STRUCTURAL_FIELDS:
                continue
            try:
                finite = float(value)
            except (TypeError, ValueError):
                continue
            if finite == finite and abs(finite) != float("inf"):
                numeric.setdefault(record.tool, set()).add(str(field))
    policies: list[FeaturePolicy] = []
    seen: set[tuple[tuple[str, tuple[str, ...]], ...]] = set()

    def append(parts: Mapping[str, Sequence[str]]) -> None:
        frozen = tuple(sorted((str(tool), tuple(sorted(set(fields)))) for tool, fields in parts.items() if fields))
        field_count = sum(len(fields) for _, fields in frozen)
        if (not frozen or frozen in seen or len(policies) >= max_policies
                or field_count > max_fields_per_policy):
            return
        seen.add(frozen)
        policy_id = "+".join(tool + ":" + ",".join(fields) for tool, fields in frozen)
        policies.append(FeaturePolicy(policy_id=policy_id, fields_by_tool={tool: fields for tool, fields in frozen}))

    primary: list[tuple[str, tuple[str, ...]]] = []
    for action in candidate.plan.actions:
        available = numeric.get(action.tool, set())
        groups = [tuple(field for field in group if field in available) for group in action.feature_sets]
        groups = [group for group in groups if group]
        if not groups:
            fields = tuple(field for field in action.expected_fields if field in available)
            groups = ([fields] if len(fields) > 1 else []) + [(field,) for field in fields]
        for group in groups:
            append({action.tool: group})
        if groups:
            primary.append((action.tool, groups[0]))
    # One cross-source candidate tests the planner's highest-priority group
    # from every action without an unconstrained Cartesian expansion.
    if len(primary) > 1:
        append(dict(primary))
    return policies


def candidate_artifact(candidate: AdaptCandidate, *, task_id: str, issued_at: datetime) -> dict[str, Any]:
    return {"candidate_id": candidate.candidate_id, "task_id": task_id, "issued_at": issued_at.isoformat(),
            "kind": "structured_external_feature_policy", "record_count": len(candidate.records),
            "tools": sorted({record.tool for record in candidate.records}), "audit": dict(candidate.audit)}


def run_adapt_event(*, task_id: str, series_id: str, issued_at: datetime, horizon_steps: int,
                    diagnostics: Mapping[str, Any], tool_config: Mapping[str, Any], feature_bank: FeatureBank,
                    planner: DeepSeekPlanner) -> AdaptCandidate | None:
    """Run one generic Adapt event and register a non-active feature candidate."""
    executor = PlannerRetrievalAdapt(planner=planner, tools=builtin_tools(tool_config, horizon_steps=horizon_steps),
                                     max_actions=int(tool_config.get("max_actions", 2)), strict_temporal_metadata=True)
    planner_diagnostics = dict(diagnostics)
    planner_diagnostics["structured_tool_context"] = dict(tool_config.get("planner_context", {}))
    candidate = executor.run(task_id=task_id, series_id=series_id, issued_at=issued_at,
                             horizon=horizon_steps, diagnostics=planner_diagnostics)
    if candidate is not None:
        feature_bank.register_candidate(candidate.candidate_id, candidate_artifact(candidate, task_id=task_id, issued_at=issued_at))
    return candidate


def run_adapt_event_with_audit(**kwargs: Any) -> tuple[AdaptCandidate | None, dict[str, Any]]:
    """Same execution path as :func:`run_adapt_event`, retaining rejection audit."""
    task_id, series_id = str(kwargs["task_id"]), str(kwargs["series_id"])
    issued_at, horizon_steps = kwargs["issued_at"], int(kwargs["horizon_steps"])
    tool_config, diagnostics = dict(kwargs["tool_config"]), dict(kwargs["diagnostics"])
    feature_bank, planner = kwargs["feature_bank"], kwargs["planner"]
    executor = PlannerRetrievalAdapt(planner=planner, tools=builtin_tools(tool_config, horizon_steps=horizon_steps),
                                     max_actions=int(tool_config.get("max_actions", 2)), strict_temporal_metadata=True)
    diagnostics["structured_tool_context"] = dict(tool_config.get("planner_context", {}))
    candidate = executor.run(task_id=task_id, series_id=series_id, issued_at=issued_at,
                             horizon=horizon_steps, diagnostics=diagnostics)
    if candidate is not None:
        feature_bank.register_candidate(candidate.candidate_id, candidate_artifact(candidate, task_id=task_id, issued_at=issued_at))
    return candidate, dict(executor.last_audit)

