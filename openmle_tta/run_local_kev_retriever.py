#!/usr/bin/env python3
"""Score Experience Cards with local Kev weights, without an HTTP service.

The worker loads the frozen Qwen3.5-0.8B base, Kev LoRA adapter and pointer
head once for this TTA stage, evaluates all candidate-card questions in one
forward pass, writes only card-id-to-relevance scores, then exits.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME = ROOT / "artifacts" / "kev-runtime"
DEFAULT_CACHE = ROOT / "artifacts" / "kev-model-cache"
DEFAULT_CHECKPOINT = (
    DEFAULT_CACHE / "hub" / "models--jaredpalmer--kev-0.8b" / "snapshots"
    / "bf75a6a8848ea6960ff2ed108d9ed44c2941174f"
)


def _load_scores(payload: Mapping[str, Any]) -> dict[str, float]:
    runtime = Path(os.environ.get("KEV_RUNTIME_PATH", str(DEFAULT_RUNTIME)))
    checkpoint = Path(os.environ.get("KEV_CHECKPOINT_PATH", str(DEFAULT_CHECKPOINT)))
    cache = Path(os.environ.get("KEV_MODEL_CACHE", str(DEFAULT_CACHE)))
    if not runtime.is_dir():
        raise RuntimeError(f"Kev runtime source directory does not exist: {runtime}")
    if not checkpoint.is_dir():
        raise RuntimeError(f"Kev checkpoint directory does not exist: {checkpoint}")
    if not cache.is_dir():
        raise RuntimeError(f"Kev model cache directory does not exist: {cache}")
    sys.path.insert(0, str(runtime))
    os.environ.setdefault("HF_HOME", str(cache))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    from kev.api import SystemOneRequest, to_answers, to_record
    from kev.checkpoint import Checkpoint, LoadOptions

    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("local Kev needs at least one candidate card")
    query = payload.get("query")
    if not isinstance(query, Mapping):
        raise ValueError("local Kev query must be an object")
    cards = [
        {"id": card["card_id"], "task_id": card.get("task_id"), "experience_card": card.get("card")}
        for card in candidates
        if isinstance(card, Mapping) and card.get("card_id")
    ]
    if not cards:
        raise ValueError("local Kev candidates require card_id")
    questions = {
        f"card_{index}": {
            "type": "noul",
            "instructions": (
                f"Would Experience Card {card['id']} materially help choose or constrain an executable "
                "policy for the current TTA stage? Judge relevance only; never treat it as current-stage proof."
            ),
        }
        for index, card in enumerate(cards)
    }
    device_setting = os.environ.get("KEV_LOCAL_DEVICE", "auto").strip().lower()
    if device_setting not in {"auto", "cpu", "cuda"}:
        raise ValueError("KEV_LOCAL_DEVICE must be auto, cpu, or cuda")
    device = "cuda" if device_setting == "auto" and torch.cuda.is_available() else device_setting
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("KEV_LOCAL_DEVICE=cuda requested but CUDA is unavailable")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    checkpoint_model = Checkpoint(str(checkpoint))
    tokenizer, model = checkpoint_model.load(
        device, LoadOptions(dtype=dtype, fused=False, cuda_graphs=False),
    )
    request = SystemOneRequest.model_validate({
        "model": "kev-local-0.8b",
        "state": {"current_tta_stage": dict(query), "experience_cards": cards},
        "questions": questions,
    })
    record, metadata = to_record(request)
    probabilities = [item.tolist() for item in model.probs(model.encode(tokenizer, record))]
    answers = to_answers(probabilities, metadata)
    return {
        str(card["id"]): float(dict(answers.get(f"card_{index}") or {}).get("noul"))
        for index, card in enumerate(cards)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("local Kev worker input must be an object")
    scores = _load_scores(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"scores": scores}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
