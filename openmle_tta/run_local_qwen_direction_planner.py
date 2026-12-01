#!/usr/bin/env python3
"""Run the local Qwen direction planner in its dedicated Python environment.

This worker uses files rather than an in-process import boundary so the
Planner's CUDA/PyTorch/Transformers stack stays isolated from Kev and the
OpenMLE/DeepSeek stage process.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "search_improve") not in sys.path:
    sys.path.insert(0, str(ROOT / "search_improve"))

from openworld_tta.direction_planner import LocalQwenDirectionPlanner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="planner context JSON")
    parser.add_argument("--output", type=Path, required=True, help="validated plan JSON")
    args = parser.parse_args()
    context = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(context, dict):
        raise ValueError("planner input must be a JSON object")
    plan = LocalQwenDirectionPlanner.from_env().plan(context)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan.payload(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
