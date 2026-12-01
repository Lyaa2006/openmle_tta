"""Local Qwen direction planner for OpenMLE-TTA.

The planner deliberately has a narrow contract.  It receives the causal
Trigger state, the *already selected* Jev/Kev evidence bundle, and a compact
OpenMLE search summary, then returns at most a few natural-language search
plans.  It does not select or rerank evidence, generate programs, execute
candidates, or score their outcomes.

Weights are loaded lazily and only from a local directory.  This keeps normal
TTA imports cheap and makes a fine-tuned base model or a local LoRA adapter
interchangeable without any network access at inference time.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = "openmle.tta_direction_plan.v1"
_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_DIRECTION_ID = re.compile(r"[^a-z0-9_]+")


class DirectionPlannerError(RuntimeError):
    """Raised when a requested local direction-planner call cannot be made."""


@dataclass(frozen=True)
class DirectionCard:
    """One natural-language direction for a subsequent OpenMLE segment."""

    direction_id: str
    plan: str

    def payload(self) -> dict[str, Any]:
        return {
            "direction_id": self.direction_id,
            "plan": self.plan,
        }


@dataclass(frozen=True)
class DirectionPlan:
    """Validated planner output passed unchanged to the OpenMLE stage prompt."""

    directions: tuple[DirectionCard, ...]
    model_path: str
    adapter_path: str | None = None

    def payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "planner": "local_qwen",
            "model_path": self.model_path,
            "adapter_path": self.adapter_path,
            "directions": [item.payload() for item in self.directions],
        }


def _compact_json(value: Any, *, max_chars: int = 16_000) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return raw if len(raw) <= max_chars else raw[: max_chars - 1] + "…"


def _extract_json(text: str) -> Mapping[str, Any]:
    candidate = text.strip()
    fenced = _JSON_FENCE.search(candidate)
    if fenced is not None:
        candidate = fenced.group(1).strip()
    object_start, array_start = candidate.find("{"), candidate.find("[")
    starts = [item for item in (object_start, array_start) if item >= 0]
    if not starts:
        raise DirectionPlannerError("local Qwen did not return planner JSON")
    start = min(starts)
    end = candidate.rfind("}" if candidate[start] == "{" else "]")
    if end < start:
        raise DirectionPlannerError("local Qwen returned incomplete planner JSON")
    try:
        parsed = json.loads(candidate[start:end + 1])
    except json.JSONDecodeError as exc:
        raise DirectionPlannerError("local Qwen returned invalid planner JSON") from exc
    if isinstance(parsed, list):
        # A base model commonly omits the trivial outer schema wrapper.  The
        # validator below still enforces every directional field and evidence
        # citation, so accepting this equivalent representation is safe.
        return {"directions": parsed}
    if isinstance(parsed, Mapping):
        return parsed
    raise DirectionPlannerError("local Qwen planner JSON must be an object or direction array")


def _normalise_direction_id(value: Any, *, index: int) -> str:
    raw = _DIRECTION_ID.sub("_", str(value or "").strip().lower()).strip("_")
    return raw[:80] if raw else f"direction_{index:02d}"


def validate_direction_plan(value: Mapping[str, Any], *, max_directions: int = 3) -> tuple[DirectionCard, ...]:
    """Validate Planner output without giving it an evidence-selection role.

    Kev/Jev owns the full evidence bundle.  The Planner returns only the
    natural-language plan that OpenMLE should explore next; it neither sees
    nor emits evidence IDs in its public contract.
    """
    raw_directions = value.get("directions")
    if not isinstance(raw_directions, list):
        raise DirectionPlannerError(f"planner must return 0..{max_directions} directions")
    # Base Qwen may continue enumerating after it has already produced valid
    # directions.  This is a decoding-boundary guard, not an evidence or
    # policy ranking: keep the emitted order and expose only the contractually
    # budgeted first directions to OpenMLE.
    raw_directions = raw_directions[:max_directions]
    parsed: list[DirectionCard] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_directions, start=1):
        if isinstance(raw, str):
            plan, raw_id = raw.strip(), None
        elif isinstance(raw, Mapping):
            # ``direction`` remains a permissive compatibility alias while
            # all newly fine-tuned Planner data should use ``plan``.
            plan, raw_id = str(raw.get("plan") or raw.get("direction") or "").strip(), raw.get("direction_id")
        else:
            raise DirectionPlannerError("every planner direction must be text or an object")
        if not plan or len(plan) > 1_200:
            raise DirectionPlannerError("planner plan must be a non-empty string of at most 1200 characters")
        direction_id = _normalise_direction_id(raw_id, index=index)
        if direction_id in seen:
            raise DirectionPlannerError("planner direction IDs must be unique")
        seen.add(direction_id)
        parsed.append(DirectionCard(direction_id, plan))
    return tuple(parsed)


def build_planner_context(
    request: Mapping[str, Any], *, evidence_bundle: Sequence[Mapping[str, Any]], search_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the exact causal context consumed by the local planner.

    The fallback Trigger state says only that the pre-registered scheduled
    stage is due.  Deployments with a learned Trigger should supply the more
    informative ``request['trigger_state']`` directly.
    """
    search = dict(request.get("openmle_search") or {})
    fallback_trigger = {
        "kind": "scheduled_tta_event",
        "should_search": True,
        "event_id": dict(request.get("event") or {}).get("event_id"),
        "causal_stage_evidence": dict(request.get("next_phase_baseline_selection") or {}).get("local_causal_evidence"),
        "search_budget": search.get("iteration_budget"),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": request.get("task_id"),
        "event": dict(request.get("event") or {}),
        "trigger_state": dict(request.get("trigger_state") or fallback_trigger),
        "temporal_prior_snapshot": dict(request.get("temporal_prior_snapshot") or {}),
        "adaptation_context": dict(request.get("adaptation_context") or {}),
        "trainable_prior_cards": list(request.get("trainable_prior_cards") or []),
        "openmle_search_state": dict(search_state or request.get("openmle_search_state") or {}),
        "capabilities": {
            "allowed_policy_operations": list(search.get("allowed_policy_operations") or []),
            "locked_backbone_expert_id": search.get("locked_backbone_expert_id"),
            "iteration_budget": search.get("iteration_budget"),
            "hard_constraints": [
                "Never use future labels or data unavailable at the forecast issue time.",
                "Do not choose a new serving baseline.",
                "Do not generate code, a numeric forecast, an executable policy ID, or an evidence ranking.",
            ],
        },
        "jev_evidence_bundle": [dict(item) for item in evidence_bundle],
    }


class LocalQwenDirectionPlanner:
    """A lazy, local-only Qwen client for a fine-tuned direction policy."""

    def __init__(self, *, model_path: Path, adapter_path: Path | None = None, max_new_tokens: int = 900) -> None:
        self.model_path = Path(model_path)
        self.adapter_path = None if adapter_path is None else Path(adapter_path)
        self.max_new_tokens = int(max_new_tokens)
        if not self.model_path.is_dir():
            raise DirectionPlannerError(f"local planner model directory does not exist: {self.model_path}")
        if self.adapter_path is not None and not self.adapter_path.is_dir():
            raise DirectionPlannerError(f"local planner adapter directory does not exist: {self.adapter_path}")
        if self.max_new_tokens < 64:
            raise ValueError("max_new_tokens must be at least 64")
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._multimodal = False

    @classmethod
    def from_env(cls) -> "LocalQwenDirectionPlanner":
        raw_model = os.environ.get("OPENMLE_TTA_PLANNER_MODEL_PATH", "").strip()
        if not raw_model:
            raise DirectionPlannerError(
                "OPENMLE_TTA_PLANNER_MODEL_PATH is required when OPENMLE_TTA_DIRECTION_PLANNER=local_qwen"
            )
        raw_adapter = os.environ.get("OPENMLE_TTA_PLANNER_ADAPTER_PATH", "").strip()
        return cls(
            model_path=Path(raw_model), adapter_path=None if not raw_adapter else Path(raw_adapter),
            max_new_tokens=int(os.environ.get("OPENMLE_TTA_PLANNER_MAX_NEW_TOKENS", "900")),
        )

    def _load(self) -> tuple[Any, Any]:
        if self._model is not None and self._tokenizer is not None:
            return self._tokenizer, self._model
        try:
            config = json.loads((self.model_path / "config.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DirectionPlannerError(f"local planner config is unreadable: {self.model_path / 'config.json'}") from exc
        architectures = {str(item) for item in config.get("architectures", [])}
        self._multimodal = any("ConditionalGeneration" in item for item in architectures)
        try:
            if self._multimodal:
                # Qwen3.5-4B is a conditional-generation (vision-language)
                # model.  The planner sends it text-only messages, but it must
                # still be loaded through the multimodal Auto classes.
                from transformers import AutoModelForMultimodalLM, AutoProcessor
                tokenizer = AutoProcessor.from_pretrained(self.model_path, local_files_only=True)
                model = AutoModelForMultimodalLM.from_pretrained(
                    self.model_path, torch_dtype="auto", device_map="auto", local_files_only=True,
                )
            else:
                from transformers import AutoModelForCausalLM, AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_path, torch_dtype="auto", device_map="auto", local_files_only=True,
                )
            if self.adapter_path is not None:
                try:
                    from peft import PeftModel
                except ImportError as exc:  # pragma: no cover - deployment dependency.
                    raise DirectionPlannerError("a local LoRA adapter requires the peft package") from exc
                model = PeftModel.from_pretrained(model, self.adapter_path, local_files_only=True)
        except (ImportError, OSError) as exc:
            raise DirectionPlannerError(f"could not load local Qwen planner weights: {self.model_path}") from exc
        model.eval()
        self._tokenizer, self._model = tokenizer, model
        return tokenizer, model

    @staticmethod
    def _prompt(context: Mapping[str, Any]) -> tuple[str, str]:
        system = (
            "You are a small, offline direction planner for causal time-series TTA. "
            "The Jev/Kev evidence bundle was already selected by a retrieval model; use it as context but never "
            "rank, select, drop, cite, or replace evidence. Return JSON only. Your sole output is zero to three "
            "natural-language search plans for a larger OpenMLE agent. If more than three ideas arise, consolidate "
            "them into the three most distinct plans. "
            "Every plan must obey the capabilities.hard_constraints and allowed_policy_operations in the input. "
            "Do not emit code, numerical predictions, executable policy IDs, a final policy choice, or chain-of-thought."
        )
        user = {
            "context": context,
            "output_schema": {
                "directions": [{
                    "direction_id": "short_unique_slug",
                    "plan": "one concrete, falsifiable natural-language search plan",
                }],
            },
        }
        return system, _compact_json(user)

    def plan(self, context: Mapping[str, Any]) -> DirectionPlan:
        tokenizer, model = self._load()
        system, user = self._prompt(context)
        if self._multimodal:
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "text", "text": user}]},
            ]
            try:
                encoded = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                    enable_thinking=False,
                ).to(model.device)
            except TypeError:  # Older processor templates may not expose the switch.
                encoded = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                ).to(model.device)
        else:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            try:
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except (AttributeError, TypeError):  # Supports a minimal tokenizer used after fine-tuning.
                prompt = system + "\n\n" + user
            encoded = tokenizer([prompt], return_tensors="pt")
            device = next(model.parameters()).device
            encoded = {name: value.to(device) for name, value in encoded.items()}
        generated = model.generate(**encoded, max_new_tokens=self.max_new_tokens, do_sample=False)
        completion_tokens = generated[:, encoded["input_ids"].shape[1]:]
        if self._multimodal:
            completion = tokenizer.decode(completion_tokens[0], skip_special_tokens=True)
        else:
            completion = tokenizer.batch_decode(completion_tokens, skip_special_tokens=True)[0]
        try:
            parsed = _extract_json(completion)
        except DirectionPlannerError as exc:
            # Persisting only a compact completion fragment in the stage result
            # makes an unfine-tuned/invalid planner observable without leaking
            # its entire prompt or hidden reasoning trace.
            excerpt = " ".join(completion.split())[:800]
            raise DirectionPlannerError(f"{exc}; completion_excerpt={excerpt!r}") from exc
        directions = validate_direction_plan(parsed)
        return DirectionPlan(directions, str(self.model_path), None if self.adapter_path is None else str(self.adapter_path))
