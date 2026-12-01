#!/usr/bin/env python3
"""Causal NYCBIKE Trigger -> Kev -> Planner -> native OpenMLE-Evo replay.

This is deliberately an orchestration layer around the untouched clean
OpenMLE-Evo implementation.  It is not the old one-shot native-tools loop.
The Evo solver drafts, improves, crosses over, executes, and evaluates Python
programs in a networkless bubblewrap sandbox.

For a historical replay, the current event's future labels remain outside the
sandbox and outside Evo until the search has finished.  The same driver can
disable Kev or the direction planner independently, while retaining their
audited position in the chain.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE_DRIVER = ROOT / "experiments" / "clean_openmle_chronos_early_tta" / "run_native_evo.py"
CACHE = ROOT / "outputs" / "nycbike_train_deepseek_rollout_cache_v1" / "chronos2.npz"
SELECTION = ROOT / "outputs" / "nycbike_tta_persistent_drift_selection_v3" / "selection.jsonl"
GLOBAL_BOARD = ROOT / "outputs" / "planner_rsi_chain_20261121" / "global_experience_board.jsonl"


def import_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


BASE = import_module(BASE_DRIVER, "native_evo_base")
sys.path.insert(0, str(ROOT / "search_improve"))
from openworld_tta.adapt_runtime import CalendarTool, OpenMeteoPreviousRunsTool  # noqa: E402
from openworld_tta.global_experience_board import GlobalExperienceBoard  # noqa: E402


def load_event(event_id: int, selection_path: Path) -> dict[str, Any]:
    for line in selection_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if int(row["event"]) == event_id:
            return row
    raise ValueError(f"event {event_id} missing from {selection_path}")


def build_trigger_request(event: dict[str, Any]) -> dict[str, Any]:
    """Stable Trigger envelope, built strictly from pre-outcome evidence."""
    return {
        "schema_version": "openmle.ts_tta_stage.v2",
        "operation": "scheduled_tta_stage_optimization",
        "task_id": "NYCBIKE/1d/chronos2",
        "event": {"event_id": str(event["event"]), "event_clock": int(event["cutoff_index"]),
                  "cutoff_clock": int(event["cutoff_index"]), "cutoff_time": event["cutoff_time"],
                  "completed_horizons": [1]},
        "temporal_prior_snapshot": event["pre_outcome_drift_summary"],
        "trigger_state": {
            "kind": "persistent_drift_trigger", "should_search": True, "event_id": str(event["event"]),
            "causal_stage_evidence": event["pre_outcome_drift_summary"],
            "search_budget": {"kind": "wall_clock_only", "seconds": 1200, "node_limit": None},
        },
        "next_phase_baseline_selection": {"selected_expert_id": "chronos2",
            "selection_is_locked_for_openmle_search": True},
        "openmle_search": {"iteration_budget": None, "locked_backbone_expert_id": "chronos2",
            "executable_policy_candidates": [{"policy_id": "chronos2_frozen", "source": "trigger_locked"}],
            "allowed_policy_operations": ["causal_augmentation", "context_selection", "normalization",
                                          "bounded_calibration", "feature_bank_policy", "keep_policy"]},
        "constraints": {"checkpoint_training": "forbidden", "future_labels": "forbidden",
                        "must_use_frozen_ledger_predictions": True,
                        "independent_walk_forward_confirmation": True, "rollback_required": True},
    }


def _utc_key(value: Any) -> str:
    """Canonical UTC key used for tool records and forecast cache timestamps."""
    text = str(value).replace("Z", "+00:00")
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat()


def materialize_structured_panels(payload: dict[str, Any], event: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create causal covariate panels for *every* pseudo-origin.

    The sandbox never makes network calls.  Calendar and archived 48-hour GFS
    forecasts are fetched once outside it and indexed by valid time.  A
    candidate therefore sees the same type of covariate at train, hidden
    validation, and sealed shadow origins.  If the weather archive cannot be
    read, the run remains valid with the deterministic calendar panel instead
    of substituting realised weather.
    """
    names = ("train", "selection", "validation", "final")
    origins = {name: np.asarray(payload[name + "_origins"], dtype=np.int64) for name in names}
    times = np.asarray(payload["times"])
    all_valid = sorted({_utc_key(np.datetime_as_string(times[int(origin + step)], timezone="UTC"))
                        for values in origins.values() for origin in values for step in range(24)})
    issue = datetime.fromisoformat(str(event["cutoff_time"]) + "+00:00")
    inputs = {"valid_times": all_valid, "latitude": 40.7128, "longitude": -74.0060,
              "hourly": ["temperature_2m", "precipitation", "rain", "wind_speed_10m", "weather_code"]}
    audit: dict[str, Any] = {"issue_time": issue.isoformat(), "web_search": {
        "enabled": False,
        "reason": "historical replay has no timestamped search-index archive; live web would violate availability",
    }, "structured_tools": []}
    records: dict[str, dict[str, dict[str, Any]]] = {}
    for tool in (CalendarTool(default_horizon_steps=24), OpenMeteoPreviousRunsTool(default_horizon_steps=24)):
        try:
            rows = tool.fetch(query="NYCBIKE causal covariates", inputs=inputs, as_of=issue)
            by_time = {_utc_key(row.fields["valid_at"]): dict(row.fields) for row in rows}
            records[tool.name] = by_time
            # Verify the provider's declared availability rather than trusting
            # a field name.  Forecast values whose vintage is late are absent.
            valid_rows = sum(1 for row in rows if row.available_at <= issue)
            audit["structured_tools"].append({"tool": tool.name, "status": "ok", "records": len(rows),
                "records_available_by_event_issue": valid_rows,
                "source": rows[0].source_url if rows else None})
        except Exception as exc:
            audit["structured_tools"].append({"tool": tool.name, "status": "unavailable", "error": str(exc)[:500]})

    calendar_fields = ("hour_of_day", "day_of_week", "is_weekend", "day_of_year")
    weather_fields = ("temperature_2m", "precipitation", "rain", "wind_speed_10m", "weather_code")
    panels: dict[str, Any] = {"calendar_fields": np.asarray(calendar_fields), "weather_fields": np.asarray(weather_fields)}
    for name, origin_values in origins.items():
        keys = [[_utc_key(np.datetime_as_string(times[int(origin + step)], timezone="UTC")) for step in range(24)]
                for origin in origin_values]
        calendar = np.asarray([[[float(records.get("calendar", {}).get(key, {}).get(field, 0.0))
                                  for field in calendar_fields] for key in row] for row in keys], dtype=np.float32)
        weather_rows = records.get("open_meteo_previous_runs", {})
        weather = np.asarray([[[float(weather_rows.get(key, {}).get(field, np.nan))
                                 for field in weather_fields] for key in row] for row in keys], dtype=np.float32)
        panels[name + "_calendar"] = calendar
        panels[name + "_weather"] = weather
    return panels, audit


def load_payload(cutoff_index: int, cache_path: Path) -> dict[str, Any]:
    with np.load(cache_path, allow_pickle=False) as archive:
        starts = np.asarray(archive["starts"], dtype=np.int64)
        base = np.asarray(archive["predictions"], dtype=np.float64).transpose(0, 2, 1)
        meta = json.loads(str(archive["metadata"].item()))
    sys.path.insert(0, str(ROOT / "benchmark" / "data" / "Traffic-Demand-Bench"))
    from eval_tsfm import protocol
    from eval_tsfm.data import load_dataset
    protocol.apply_setting("A")
    dataset = load_dataset("NYCBIKE")
    ids = np.asarray(meta["active_node_indices"], dtype=np.int64)
    values = np.asarray(dataset.data[:, ids], dtype=np.float64)
    pos = np.flatnonzero(starts == int(starts[cutoff_index]))
    if len(pos) != 1:
        raise ValueError("trigger cutoff is absent or ambiguous in frozen forecast cache")
    cutoff = int(starts[cutoff_index])
    # Three ordered historical stages: fit, Evo-hidden selection, Evo-hidden
    # confirmation.  The actual triggered future is a fourth sealed stage.
    train_mask = (starts >= cutoff - 365 * 24) & (starts < cutoff - 112 * 24)
    selection_mask = (starts >= cutoff - 112 * 24) & (starts < cutoff - 56 * 24)
    validation_mask = (starts >= cutoff - 56 * 24) & (starts < cutoff - 28 * 24)
    final_mask = (starts >= cutoff) & (starts < cutoff + 28 * 24)
    for name, mask, minimum in (("train", train_mask, 32), ("selection", selection_mask, 8),
                                ("validation", validation_mask, 8), ("outer_shadow", final_mask, 14)):
        if int(mask.sum()) < minimum:
            raise ValueError(f"insufficient {name} origins in cache: {int(mask.sum())}")
    targets = np.stack([values[origin:origin + 24] for origin in starts])
    histories = np.stack([values[origin - 336:origin] for origin in starts])
    # Every exposed array now uses the exact same active-station order.  The
    # old 200-versus-140 mismatch made spatial candidates silently fall back.
    full_contexts = np.stack([values[origin - 168:origin] for origin in starts]).astype(np.float32)
    scale = np.maximum(values[int(dataset.train_start):int(dataset.val_start)].std(axis=0), 1e-6)
    return {"train_base": base[train_mask], "train_target": targets[train_mask], "train_history": full_contexts[train_mask],
            "precutoff_full_history": values[int(dataset.train_start):cutoff].astype(np.float32),
            "selection_base": base[selection_mask], "selection_target": targets[selection_mask], "selection_history": full_contexts[selection_mask],
            "validation_base": base[validation_mask], "validation_history": histories[validation_mask],
            "validation_full_history": full_contexts[validation_mask], "validation_target": targets[validation_mask],
            "final_base": base[final_mask], "final_history": histories[final_mask],
            "final_full_history": full_contexts[final_mask], "final_target": targets[final_mask],
            "scale": scale, "channel_ids": ids, "times": np.asarray(dataset.times),
            "train_origins": starts[train_mask], "selection_origins": starts[selection_mask],
            "validation_origins": starts[validation_mask], "final_origins": starts[final_mask],
            "annual_ledger_base": base[starts < cutoff], "annual_ledger_target": targets[starts < cutoff],
            "annual_ledger_origins": starts[starts < cutoff],
            "slices": {"fit_origins": int(train_mask.sum()), "precutoff_selection_origins": int(selection_mask.sum()),
                        "hidden_confirmation_origins": int(validation_mask.sum()), "sealed_outer_shadow_origins": int(final_mask.sum()),
                        "cutoff_origin": cutoff}}


class TriggeredCausalTask(BASE.CausalChronosTask):
    def __init__(self, *args: Any, chain_context: dict[str, Any], structured_panels: dict[str, Any],
                 diagnostics: dict[str, Any], annual_ledger: dict[str, Any], **kwargs: Any) -> None:
        self.chain_context = chain_context
        self.structured_panels = structured_panels
        self.diagnostics = diagnostics
        self.annual_ledger = annual_ledger
        super().__init__(*args, **kwargs)
        (self.data_dir / "chain_context.json").write_text(json.dumps(chain_context, indent=2), encoding="utf-8")
        (self.data_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
        # Train/selection covariates are causally complete; the evaluator swaps
        # exact evaluation covariates immediately before every sandbox call.
        np.savez_compressed(self.data_dir / "structured_history.npz",
                            train_calendar=structured_panels["train_calendar"],
                            train_weather=structured_panels["train_weather"],
                            selection_calendar=structured_panels["selection_calendar"],
                            selection_weather=structured_panels["selection_weather"],
                            calendar_fields=structured_panels["calendar_fields"],
                            weather_fields=structured_panels["weather_fields"])
        np.savez_compressed(self.data_dir / "annual_residual_ledger.npz", **annual_ledger)

    def _sandbox(self, code: str, *, base: np.ndarray, history: np.ndarray, full_history: np.ndarray,
                 tag: str) -> tuple[np.ndarray | None, str, float, int | None, bool]:
        if tag not in {"validation", "final"}:
            raise ValueError(f"unknown evaluator tag {tag}")
        np.savez_compressed(self.data_dir / "eval_structured.npz",
                            calendar=self.structured_panels[tag + "_calendar"],
                            weather=self.structured_panels[tag + "_weather"],
                            calendar_fields=self.structured_panels["calendar_fields"],
                            weather_fields=self.structured_panels["weather_fields"])
        return super()._sandbox(code, base=base, history=history, full_history=full_history, tag=tag)

    def prepare(self, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        state, info = super().prepare(**kwargs)
        summary = json.dumps({"trigger": self.chain_context["trigger_state"], "kev": self.chain_context["kev"],
                              "planner": self.chain_context["planner"], "tools": self.chain_context["tools"]}, ensure_ascii=False)
        info["task_description"] = """You are optimizing a causal multivariate forecasting sidecar for a frozen Chronos-2 forecaster.
Write exactly one Python code block defining:

    def adapt(train_base, train_target, eval_base, train_history, eval_history):
        ...
        return prediction

All forecasting arrays use the same fixed order of 140 active NYCBIKE stations:
`train_base`, `train_target`, and `eval_base` have shape (origins, 24, 140);
`train_history` and `eval_history` have shape (origins, 168, 140).  No hidden
200-to-140 station mapping exists.  `/data/precutoff_full_history.npy` is the
same 140-station panel ending strictly before the trigger cutoff.  Any fitted
state must use only train data and this pre-cutoff panel.

Read-only causal covariates are available. `/data/structured_history.npz`
contains calendar and archived 48-hour GFS forecast values at every training
and pre-cutoff selection origin. `/data/eval_structured.npz` contains matching
covariates for the current evaluation origins.  Its rows are aligned to
`eval_base`; it never contains targets.  Missing weather values are NaN and
must not be replaced by realised weather. `/data/diagnostics.json` supplies
pre-cutoff descriptive statistics only.

`/data/annual_residual_ledger.npz` contains mature pre-cutoff frozen
forecast/target pairs from earlier years with their real UTC origin times. To
use annual recurrence, require agreement across multiple prior annual analogues
and retain an identity fallback when that condition fails.

Validation labels, the triggered event's labels, and files outside
/data,/work,/chronos2 are unavailable. Network access is unavailable. You may
use numpy, pandas, sklearn, or torch and may invent any causal method; there
is no built-in algorithm template. Seek a materially robust out-of-sample
gain, not a cosmetic offset. Return exactly eval_base.shape and no prose
outside the Python code block.

Pre-outcome chain context: """ + summary
        return state, info


def causal_diagnostics(payload: dict[str, Any]) -> dict[str, Any]:
    history = np.asarray(payload["precutoff_full_history"], dtype=np.float64)
    sample = history[-min(len(history), 24 * 180):]
    centered = sample - sample.mean(axis=0, keepdims=True)
    scale = np.sqrt(np.square(centered).sum(axis=0)) + 1e-12
    def mean_acf(lag: int) -> float:
        if len(centered) <= lag:
            return float("nan")
        return float(np.mean(np.sum(centered[lag:] * centered[:-lag], axis=0) /
                             (scale * scale)))
    corr = np.corrcoef(sample[-min(1000, len(sample)):], rowvar=False)
    off_diag = corr[~np.eye(corr.shape[0], dtype=bool)]
    residual = np.asarray(payload["train_target"], dtype=np.float64) - np.asarray(payload["train_base"], dtype=np.float64)
    return {"stations": int(sample.shape[1]), "precutoff_hours": int(history.shape[0]),
            "mean_acf_lag_24": mean_acf(24), "mean_acf_lag_168": mean_acf(168),
            "mean_abs_cross_station_correlation": float(np.nanmean(np.abs(off_diag))),
            "train_residual_mae": float(np.abs(residual).mean()),
            "note": "descriptive pre-cutoff diagnostics; not evaluator targets"}


def run(args: argparse.Namespace) -> None:
    run_started = time.monotonic()
    event = load_event(args.event, args.selection)
    request = build_trigger_request(event)
    payload = load_payload(int(event["cutoff_index"]), args.cache)
    structured_panels, structured_audit = materialize_structured_panels(payload, event)
    diagnostics = causal_diagnostics(payload)
    board = GlobalExperienceBoard(args.experience_board)
    if args.kev == "on":
        retrieval = board.retrieve(request, use_retrieval_model=True)
        kev = retrieval.audit_payload()
        kev["context"] = retrieval.prompt_context()
    else:
        kev = {"selector": "disabled", "candidate_count": 0, "selected": [], "reason": "--kev off"}
    if args.planner == "on":
        # Planner is intentionally evidence-only. A no-evidence result is a
        # valid chain outcome and does not cause an invented direction.
        stage = import_module(ROOT / "scripts" / "direction_stage.py", "direction_stage")
        planner = stage._direction_plan(request, None if args.kev == "off" else retrieval)
    else:
        planner = {"status": "disabled", "reason": "--planner off", "directions": []}
    if args.planner_hypothesis:
        # Explicit operator hypothesis for an ablation.  It is deliberately
        # not represented as retrieved evidence or as a claim about realised
        # weather/outcomes at this event.
        planner = {
            "schema_version": "openmle.tta_direction_plan.v1",
            "status": "operator_supplied_hypothesis",
            "source": "user_requested_planner_ablation",
            "directions": [{"direction_id": "weather_gated_periodic_residual",
                "plan": str(args.planner_hypothesis)}],
            "rules": ["This is a hypothesis, not evidence of gain.",
                      "Use only archived forecast vintages available at each origin.",
                      "Require causal pseudo-origin validation and fall back to frozen Chronos-2 on failure."],
        }
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    BASE.load_dotenv(ROOT / ".env")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY is required for native Evo operators")
    os.environ.setdefault("LOGGING_DIR", str(out / "logs"))
    api = BASE.imports_from_clean_source()
    api["config_logger"](None)
    chain_context = {"trigger_state": request["trigger_state"], "kev": kev, "planner": planner,
                     "tools": structured_audit, "causal_protocol": {"future_labels_visible_to_evo": False,
                     "outer_shadow_labels_visible_before_search": False, "sandbox_network": "disabled"}}
    (out / "chain_audit.json").write_text(json.dumps(chain_context, indent=2), encoding="utf-8")
    # The advertised limit covers Trigger/Kev/Planner/tool materialisation as
    # well as the native search, rather than quietly granting Evo another 20m.
    deadline = run_started + float(args.max_seconds)
    remaining_seconds = max(5, int(deadline - time.monotonic()))
    task = TriggeredCausalTask(api=api, out=out, scale=payload["scale"], deadline=deadline, chain_context=chain_context,
        structured_panels=structured_panels, diagnostics=diagnostics,
        annual_ledger={"base": payload["annual_ledger_base"], "target": payload["annual_ledger_target"],
                       "origins": payload["annual_ledger_origins"],
                       "times": payload["times"][payload["annual_ledger_origins"]]},
        **{key: payload[key] for key in ("train_base", "train_target", "train_history", "precutoff_full_history",
            "selection_base", "selection_target", "selection_history", "validation_base", "validation_history",
            "validation_full_history", "validation_target", "final_base", "final_history", "final_full_history", "final_target")})
    state, task_info = task.prepare()
    solver, solver_config = BASE.make_solver(api, task_info, out)
    # No node, generation, per-generation, island-size, or token ceiling
    # participates in termination.  Only the common 20-minute deadline may
    # stop the search.  One individual per generation lets the native solver
    # observe that deadline between every candidate rather than in batches.
    unbounded = 2_147_483_647
    solver_config.step_limit = unbounded
    solver_config.num_generations = unbounded
    solver_config.individuals_per_generation = 1
    solver_config.max_island_size = unbounded
    solver_config.max_debug_depth = unbounded
    solver_config.max_debug_time = float(remaining_seconds)
    for operator in solver_config.operators.values():
        operator.llm.generation_kwargs.pop("max_tokens", None)
        operator.llm.generation_kwargs["timeout"] = remaining_seconds
    solver_config.max_wall_time_secs = float(remaining_seconds)
    solver_config.time_limit_secs = remaining_seconds
    Node, WorstMetricValue = api["Node"], api["WorstMetricValue"]
    root = Node(code="", plan="root", analysis="", metric=WorstMetricValue(maximize=False), is_buggy=True)
    root.absorb_exec_result(None); solver.journal.append(root)
    baseline = Node(code=BASE.BASELINE_CODE, plan="Chronos-2 frozen warm start", parents=[root], operators_used=["warm_start"])
    state, baseline_eval = task.step_task(state, BASE.BASELINE_CODE)
    solver.parse_eval_result(baseline, baseline_eval); solver.journal.append(baseline)
    task.baseline_scores = task._score(payload["validation_base"], payload["validation_target"])
    solver.state.current_step, solver.state.current_generation, solver.root_node = len(solver.journal), 1, root
    solver.data_preview = "no data preview available"
    config = {"schema_version": "nycbike.trigger_kev_planner.native_openmle_evo.v1", "max_seconds": args.max_seconds,
              "remaining_native_evo_seconds": remaining_seconds, "search_limits": {
                  "node_limit": None, "generation_limit": None, "token_limit": None,
                  "termination": "wall_clock_only"},
              "event": event, "kev_mode": args.kev, "planner_mode": args.planner, "data_slices": payload["slices"],
              "channels": payload["channel_ids"].tolist(), "openmle_source": str(BASE.CLEAN),
              "openmle_source_modified": False, "sandbox": "bubblewrap/no-network/read-only-data"}
    (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps({"event": "native_evo_tree_search_started", "output": str(out), "baseline_validation_mae": baseline.metric.value}, indent=2), flush=True)
    state, best_code, best_node = solver(task, state)
    final = task.evaluate_final(best_code) if best_code else {"status": "no_valid_solution"}
    frozen_outer = task._score(payload["final_base"], payload["final_target"])
    best_inner = None if best_node is None else float(best_node.metric.value)
    inner_gain = None if best_inner is None else (task.baseline_scores["mae"] - best_inner) / max(task.baseline_scores["mae"], 1e-12)
    outer_gain = None
    if final.get("status") == "ok":
        outer_gain = (frozen_outer["mae"] - float(final["metrics"]["mae"])) / max(frozen_outer["mae"], 1e-12)
    # This admission gate is intentionally post-search. It does not constrain
    # OpenMLE exploration; it prevents cosmetic gains from being promoted or
    # written back as experience.
    promotion = {"minimum_relative_mae_gain": 0.01, "inner_relative_gain": inner_gain,
                 "outer_relative_gain": outer_gain,
                 "eligible": bool(inner_gain is not None and outer_gain is not None and
                                  inner_gain >= 0.01 and outer_gain >= 0.01)}
    report = {"schema_version": config["schema_version"], "status": "complete", "best_validation_mae": None if best_node is None else best_node.metric.value,
              "best_node_id": None if best_node is None else best_node.id, "sealed_outer_shadow": final,
              "frozen_outer": frozen_outer, "promotion_gate": promotion,
              "nodes": len(solver.journal.nodes), "future_labels_fed_to_evo": False}
    (out / "final_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--event", type=int, required=True)
    parser.add_argument("--selection", type=Path, required=True, help="External causal trigger events JSONL")
    parser.add_argument("--cache", type=Path, required=True, help="External frozen forecast cache NPZ")
    parser.add_argument("--kev", choices=("on", "off"), default="on")
    parser.add_argument("--planner", choices=("on", "off"), default="on")
    parser.add_argument("--planner-hypothesis", default="",
        help="Operator-supplied, explicitly non-evidentiary direction for a Planner ablation.")
    parser.add_argument("--experience-board", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=1200)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
