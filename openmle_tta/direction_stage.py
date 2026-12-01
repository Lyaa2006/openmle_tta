"""Direction planner adapter for native OpenMLE-Evo."""
from __future__ import annotations
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "search_improve"))
from openworld_tta.direction_planner import DirectionPlannerError, build_planner_context, validate_direction_plan
from openworld_tta.global_experience_board import ExperienceRetrieval

def _planner_evidence_bundle(retrieval: ExperienceRetrieval | None) -> list[dict[str, Any]]:
    """Preserve the full Jev/Kev selection for both planner and OpenMLE.

    This is a serialization boundary only: it intentionally does not rescore
    or filter the evidence selected by the retrieval model.
    """
    if retrieval is None:
        return []
    return [
        {
            "evidence_id": item.card_id,
            "relevance": item.score,
            "selector": item.source,
            "available_after_cutoff": item.card.get("available_after_cutoff"),
            "card": item.card.get("card", item.card),
        }
        for item in retrieval.selected
    ]


def _direction_plan(request: dict[str, Any], retrieval: ExperienceRetrieval | None) -> dict[str, Any]:
    """Optionally invoke local Qwen in a dedicated Python environment.

    ``off`` is the compatibility default.  An operator must explicitly set
    ``OPENMLE_TTA_DIRECTION_PLANNER=local_qwen`` and
    ``OPENMLE_TTA_PLANNER_PYTHON`` once local weights and any fine-tuned
    adapter are ready. The parent process never imports torch or transformers.
    """
    mode = os.environ.get("OPENMLE_TTA_DIRECTION_PLANNER", "off").strip().lower()
    evidence_bundle = _planner_evidence_bundle(retrieval)
    if mode in {"", "off", "disabled", "none"}:
        return {
            "schema_version": "openmle.tta_direction_plan.v1",
            "status": "disabled",
            "reason": "OPENMLE_TTA_DIRECTION_PLANNER is not local_qwen",
            "directions": [],
            "jev_evidence_bundle": evidence_bundle,
        }
    if mode != "local_qwen":
        raise DirectionPlannerError("OPENMLE_TTA_DIRECTION_PLANNER must be 'off' or 'local_qwen'")
    if not evidence_bundle:
        return {
            "schema_version": "openmle.tta_direction_plan.v1",
            "status": "no_evidence",
            "reason": "Jev/Kev selected no evidence; planner was not asked to invent a direction",
            "directions": [],
            "jev_evidence_bundle": [],
        }
    context = build_planner_context(request, evidence_bundle=evidence_bundle)
    planner_python = os.environ.get("OPENMLE_TTA_PLANNER_PYTHON", "").strip()
    if not planner_python:
        raise DirectionPlannerError(
            "OPENMLE_TTA_PLANNER_PYTHON must point to the dedicated Qwen planner environment"
        )
    worker = ROOT / "openmle_tta" / "run_local_qwen_direction_planner.py"
    timeout_seconds = int(os.environ.get("OPENMLE_TTA_PLANNER_TIMEOUT_SECONDS", "600"))
    with tempfile.TemporaryDirectory(prefix="openmle-tta-direction-plan-") as scratch:
        scratch_dir = Path(scratch)
        input_path, output_path = scratch_dir / "context.json", scratch_dir / "plan.json"
        input_path.write_text(json.dumps(context, ensure_ascii=False), encoding="utf-8")
        completed = subprocess.run(
            [planner_python, str(worker), "--input", str(input_path), "--output", str(output_path)],
            cwd=ROOT, capture_output=True, text=True, timeout=timeout_seconds, check=False,
            env=dict(os.environ),
        )
        if completed.returncode or not output_path.is_file():
            detail = (completed.stderr or completed.stdout)[-2000:]
            raise DirectionPlannerError("local Qwen direction worker failed: " + detail)
        try:
            payload = json.loads(output_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DirectionPlannerError("local Qwen direction worker wrote invalid JSON") from exc
    if not isinstance(payload, dict):
        raise DirectionPlannerError("local Qwen direction worker did not write an object")
    validate_direction_plan(payload)
    payload.update({"status": "ok", "context_schema_version": context["schema_version"], "jev_evidence_bundle": evidence_bundle})
    return payload


