#!/usr/bin/env python3
"""Run a clean-OpenMLE Evo search over causal multivariate spatial adapters.

This driver deliberately keeps *method choice* with the original OpenMLE
draft/improve/crossover operators.  Its own role is only to create an
information-safe time-series task:

* every learned candidate parameter is fit only on the prefix ending 2025-07-01;
* candidates can inspect all 200 stations in that prefix and their own causal
  issue-time spatial context, rather than only the 16 scored stations;
* validation and final targets stay in the evaluator process, outside bwrap;
* generated code runs without network or access to the repository/workspace;
* the original clean ``dojo.solvers.evo.Evolutionary`` selects candidates from
  deterministic validation fitness.

The final block is never mounted during search and is scored exactly once once
the 20-minute search completes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "vendor" / "OpenRSI-clean-71ae803" / "OpenMLE-Evo"
AIRA_SRC = CLEAN / "third_party" / "aira-evo" / "src"
CACHE = ROOT / "outputs" / "traffic_demand_zero_shot_cache_1d" / "NYCBIKE" / "chronos2.npz"
HISTORICAL_LEDGER = ROOT / "outputs" / "nycbike_pre20250701_chronos_rolling_ledger_v1.npz"
CHRONOS_ENV = Path(os.environ.get("OPENMLE_TTA_SANDBOX_ENV", "/path/to/sandbox-env"))
CHRONOS_CHECKPOINT = Path(os.environ.get("OPENMLE_TTA_CHRONOS_CHECKPOINT", "/path/to/chronos-2"))
CHRONOS_RUNNER = ROOT / "experiments" / "chronos2_full_finetune_noleak" / "run_nycbike_early_finetune.py"


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'").strip('"'))


def imports_from_clean_source() -> dict[str, Any]:
    """Import all OpenMLE classes after making the pristine tree authoritative."""
    sys.path[:0] = [str(CLEAN), str(AIRA_SRC)]
    from dojo.config_dataclasses.client.base import ClientConfig
    from dojo.config_dataclasses.llm.generic_llm import GenericLLMConfig
    from dojo.config_dataclasses.llm.jinjaprompt import JinjaPromptConfig
    from dojo.config_dataclasses.operators.base import OperatorConfig
    from dojo.config_dataclasses.operators.memory import MemoryOpConfig
    from dojo.config_dataclasses.solver.evo import EvolutionarySolverConfig
    from dojo.core.interpreters.base import ExecutionResult
    from dojo.core.solvers.utils.journal import Node
    from dojo.core.solvers.utils.metric import WorstMetricValue
    from dojo.core.tasks.constants import AUX_EVAL_INFO, EXECUTION_OUTPUT, TASK_DESCRIPTION, VALIDATION_FITNESS
    from dojo.solvers.evo.evo import Evolutionary
    from dojo.utils.logger import config_logger
    return locals()


BASELINE_CODE = '''import numpy as np

def adapt(train_base, train_target, eval_base, train_history, eval_history):
    """Frozen Chronos-2 warm start: preserve its issued forecast unchanged."""
    return np.asarray(eval_base, dtype=np.float64)
'''


SANDBOX_EVALUATOR = r'''import os
import resource
import numpy as np

# Bound a generated candidate even if it tries to allocate/fork aggressively.
resource.setrlimit(resource.RLIMIT_CPU, (600, 601))
resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))

from candidate import adapt
train = np.load('/data/train.npz', allow_pickle=False)
payload = adapt(train['base'], train['target'], np.load('/data/eval_base.npy', allow_pickle=False),
                train['history'], np.load('/data/eval_history.npy', allow_pickle=False))
prediction = np.asarray(payload, dtype=np.float64)
expected = np.load('/data/eval_base.npy', allow_pickle=False).shape
if prediction.shape != expected:
    raise ValueError(f'adapt returned {prediction.shape}; expected {expected}')
if not np.isfinite(prediction).all():
    raise ValueError('adapt returned NaN or infinity')
np.save('/work/prediction.npy', prediction)
print('candidate completed', prediction.shape)
'''


class CausalChronosTask:
    """Task API consumed by the unmodified clean Evo solver."""

    def __init__(self, *, api: dict[str, Any], out: Path, train_base: np.ndarray, train_target: np.ndarray,
                 train_history: np.ndarray, precutoff_full_history: np.ndarray,
                 selection_base: np.ndarray, selection_target: np.ndarray, selection_history: np.ndarray,
                 validation_base: np.ndarray, validation_history: np.ndarray, validation_full_history: np.ndarray,
                 validation_target: np.ndarray, final_base: np.ndarray, final_history: np.ndarray,
                 final_full_history: np.ndarray, final_target: np.ndarray, scale: np.ndarray, deadline: float) -> None:
        self.api, self.out, self.scale, self.deadline = api, out, scale, deadline
        self.validation_target, self.final_target = validation_target, final_target
        self.final_base, self.final_history = final_base, final_history
        self.validation_full_history, self.final_full_history = validation_full_history, final_full_history
        self.baseline_scores: dict[str, float] | None = None
        self.stop_requested = False
        self.counter = 0
        self.data_dir = out / "sandbox_data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.data_dir / "train.npz", base=train_base, target=train_target, history=train_history)
        np.savez_compressed(self.data_dir / "precutoff_model_selection.npz", base=selection_base,
                            target=selection_target, history=selection_history)
        # This is the only array on which a candidate may fit PCA, a factor
        # decoder, or any other learnable spatial component.
        np.save(self.data_dir / "precutoff_full_history.npy", precutoff_full_history, allow_pickle=False)
        np.save(self.data_dir / "validation_base.npy", validation_base)
        np.save(self.data_dir / "validation_history.npy", validation_history)
        np.save(self.data_dir / "validation_full_history.npy", validation_full_history, allow_pickle=False)
        # No validation target, final base/history, or final target is written here during search.

    def prepare(self, **_: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        description = """You are optimizing a causal multivariate forecasting sidecar for a frozen Chronos-2 forecaster.
The warm-start program returns Chronos-2's issue-time forecast. Write exactly one Python code block defining:

    def adapt(train_base, train_target, eval_base, train_history, eval_history):
        ...
        return prediction

Inputs are float arrays. `train_base` / `train_target` are matched frozen-Chronos forecasts and revealed labels at
historical origins before 2025-05-01. `train_history` is the preceding 168-hour all-200-station context for those
same origins. `eval_base` is Chronos-2's forecast at later issue times; `eval_history` contains the 16 scored
stations before their respective origins. The sandbox additionally exposes:

* `/data/precutoff_full_history.npy`: hourly observed flows for all 200 stations, ending strictly before
  2025-07-01.  Any fitted parameter (PCA, clustering, decoder, calibration) must use this file only.
* `/data/validation_full_history.npy`: for each evaluation origin, its preceding 168 hours for all 200 stations.
  These are causal encoder inputs only; do not fit or tune parameters across these rows.
* `/data/precutoff_model_selection.npz`: an entirely pre-cutoff later historical block.  Use it only to choose
  rank/regularization/gating among models fit on `train.npz`; do not fit final coefficients on its labels.

The service has strong cross-station dependence. Scalar residual offset/scale corrections have repeatedly failed.
Seek a structurally different, conservative causal method: for example a low-dimensional shared spatial state,
clustered residual dynamics, a periodic multivariate component, or a safe gate/fusion.  You may use numpy,
sklearn, or torch, but the full history is deliberately available so that a solution is not limited to the 16
scored stations. The return must have exactly eval_base.shape.

You may autonomously choose whether to retain the baseline, fit a small adapter, fine-tune a model, or use any
causal algorithm available in numpy/pandas/sklearn/torch. A read-only Chronos-2 checkpoint is available at
/chronos2 inside the sandbox. You must not use network access, files outside /data,/work,/chronos2, or any future
labels. Do not print an explanation outside the Python code block."""
        return {}, {self.api["TASK_DESCRIPTION"]: description, "lower_is_better": True,
                                        "data_description": "A rolling historical forecast-label ledger is split before the fixed 2025-07-01 cutoff: "
                                        "candidate-train ends 2025-05-01 and candidate-selection is May--June. All 200 stations are available through the cutoff. "
                                        "The evaluator scores only 16 stations and withholds all validation labels. "
                                        "Pre-cutoff PCA diagnostics: rank-8/16/32 capture substantial shared variation; "
                                        "use them only as structural evidence, not as a claim of future gain.",
                    "public_system_prompt": "Act autonomously. Seek real out-of-sample improvement, explore a new method family when scalar corrections fail, and preserve causal validity.",
                    "public_user_prompt": "Return only executable Python defining adapt(...)."}

    def _sandbox(self, code: str, *, base: np.ndarray, history: np.ndarray, full_history: np.ndarray,
                 tag: str) -> tuple[np.ndarray | None, str, float, int | None, bool]:
        self.counter += 1
        remaining = max(0.0, self.deadline - time.monotonic())
        if remaining < 5.0:
            self.stop_requested = True
            return None, "global 20-minute deadline reached before candidate execution", 0.0, None, True
        work = self.out / "sandbox_runs" / f"{self.counter:03d}_{tag}"
        work.mkdir(parents=True, exist_ok=True)
        (work / "candidate.py").write_text(code, encoding="utf-8")
        (work / "evaluate.py").write_text(SANDBOX_EVALUATOR, encoding="utf-8")
        np.save(self.data_dir / "eval_base.npy", base)
        np.save(self.data_dir / "eval_history.npy", history)
        np.save(self.data_dir / "eval_full_history.npy", full_history)
        # The sandbox sees no labels and no repository mount. The environment is read-only except /work.
        command = [
            "bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--ro-bind", "/usr", "/usr", "--ro-bind", "/bin", "/bin",
            "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
            "--ro-bind", str(CHRONOS_ENV), "/venv", "--ro-bind", str(CHRONOS_CHECKPOINT), "/chronos2",
            "--ro-bind", str(self.data_dir), "/data", "--bind", str(work), "/work", "--chdir", "/work",
            "--setenv", "PATH", "/venv/bin:/usr/bin:/bin", "--setenv", "HOME", "/tmp", "--setenv", "PYTHONPATH", "",
            "/venv/bin/python", "/work/evaluate.py",
        ]
        started = time.monotonic()
        timeout = min(600.0, max(1.0, remaining - 2.0))
        try:
            completed = subprocess.run(command, text=True, capture_output=True, timeout=timeout,
                                       start_new_session=True)
            elapsed = time.monotonic() - started
            text = (completed.stdout + "\n" + completed.stderr)[-12000:]
            prediction_path = work / "prediction.npy"
            prediction = np.load(prediction_path, allow_pickle=False) if completed.returncode == 0 and prediction_path.is_file() else None
            return prediction, text, elapsed, completed.returncode, False
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - started
            text = ((exc.stdout or "") + "\n" + (exc.stderr or ""))[-12000:]
            return None, "candidate timeout after %.1fs\n%s" % (timeout, text), elapsed, None, True

    def _score(self, prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
        error = (prediction - target) / self.scale[None, None, :]
        mae, mse = float(np.abs(error).mean()), float(np.square(error).mean())
        return {"mae": mae, "mse": mse, "rmse": float(np.sqrt(mse))}

    def step_task(self, state: dict[str, Any], action: str) -> tuple[dict[str, Any], dict[str, Any]]:
        prediction, output, elapsed, exit_code, timed_out = self._sandbox(action, base=np.load(self.data_dir / "validation_base.npy"),
            history=np.load(self.data_dir / "validation_history.npy"),
            full_history=np.load(self.data_dir / "validation_full_history.npy"), tag="validation")
        ExecutionResult = self.api["ExecutionResult"]
        result: dict[str, Any] = {self.api["EXECUTION_OUTPUT"]: ExecutionResult(term_out=[output], exec_time=elapsed,
            exit_code=exit_code if exit_code is not None else 124, timed_out=timed_out)}
        if prediction is None:
            result.update({self.api["VALIDATION_FITNESS"]: None,
                           self.api["AUX_EVAL_INFO"]: {"status": "timeout" if timed_out else "error", "feedback": output},
                           "valid_solution": False})
            return state, result
        scores = self._score(prediction, self.validation_target)
        card = {"method_evidence": "held-out causal validation", **scores}
        if self.baseline_scores is not None:
            card.update({"baseline_mae": self.baseline_scores["mae"], "baseline_mse": self.baseline_scores["mse"],
                         "delta_mae_vs_frozen": scores["mae"] - self.baseline_scores["mae"],
                         "delta_mse_vs_frozen": scores["mse"] - self.baseline_scores["mse"]})
        # The evaluator, rather than the sandbox, supplies this experience card.
        # It contains no labels and is the missing feedback path in the prior run.
        output = output + "\nEXPERIENCE_CARD (held-out evaluator evidence):\n" + json.dumps(card, sort_keys=True) + "\n"
        result.update({self.api["EXECUTION_OUTPUT"]: ExecutionResult(term_out=[output], exec_time=elapsed,
            exit_code=exit_code if exit_code is not None else 124, timed_out=timed_out),
                       self.api["VALIDATION_FITNESS"]: scores["mae"],
                       self.api["AUX_EVAL_INFO"]: {"status": "ok", "feedback": json.dumps(card), **card},
                       "valid_solution": True})
        return state, result

    def evaluate_final(self, code: str) -> dict[str, Any]:
        prediction, output, elapsed, exit_code, timed_out = self._sandbox(
            code, base=self.final_base, history=self.final_history, full_history=self.final_full_history, tag="final")
        if prediction is None:
            return {"status": "timeout" if timed_out else "error", "feedback": output, "seconds": elapsed}
        return {"status": "ok", "seconds": elapsed, "metrics": self._score(prediction, self.final_target)}

    def close(self, _: dict[str, Any]) -> None:
        return None


def make_solver(api: dict[str, Any], task_info: dict[str, Any], out: Path) -> Any:
    ClientConfig, GenericLLMConfig = api["ClientConfig"], api["GenericLLMConfig"]
    JinjaPromptConfig, OperatorConfig = api["JinjaPromptConfig"], api["OperatorConfig"]
    MemoryOpConfig, Config = api["MemoryOpConfig"], api["EvolutionarySolverConfig"]
    endpoint = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
    # LiteLLM/OpenAI appends /chat/completions itself, whereas the project .env
    # may hold the complete endpoint used by the lightweight adapter.
    if endpoint.endswith("/chat/completions"):
        endpoint = endpoint[: -len("/chat/completions")]
    client = ClientConfig(api="litellm", model_id=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
        base_url=endpoint, api_key=os.environ["DEEPSEEK_API_KEY"],
        use_azure_client=False, provider="selfhosted")
    common = "Return exactly one Python code block and no prose outside it."
    draft = "{{task_description}}\n\n" + common
    improve = "{{task_description}}\n\nPrevious code:\n{{prev_code}}\n\nEvaluator experience card:\n{{prev_terminal_output}}\n\nRelated experience cards:\n{{memory}}\n\nUse the measured deltas to abandon weak scalar families and improve it.\n" + common
    cross = "{{task_description}}\n\nCandidate A:\n{{prev_code1}}\n\nCandidate B:\n{{prev_code2}}\n\nRelated experience cards:\n{{memory}}\n\nSynthesize a better causal implementation; preserve the mechanism associated with measured improvement.\n" + common
    # The native debug operator deliberately has a different input contract
    # from ``improve`` (prev_buggy_code/execution_output).  This adapter is
    # external to the clean source tree and lets Evo repair an invalid child.
    debug = "{{task_description}}\n\nBuggy candidate:\n{{prev_buggy_code}}\n\nSandbox feedback:\n{{execution_output}}\n\nFix the candidate so it obeys the array contract, then improve it if possible.\n" + common
    def operator(template: str) -> Any:
        prompt = JinjaPromptConfig(template=template, input_variables=[])
        return OperatorConfig(llm=GenericLLMConfig(client=client, generation_kwargs={"temperature": 0.7, "max_tokens": 8192, "timeout": 90}),
            system_message_prompt_template=JinjaPromptConfig(template="You are an autonomous ML engineer.", input_variables=[]),
            init_user_message_prompt_template=prompt, user_message_prompt_template=prompt)
    operators = {"draft": operator(draft), "improve": operator(improve), "crossover": operator(cross),
                 "debug": operator(debug), "analyze": operator(draft)}
    cfg = Config(step_limit=16, available_packages=["numpy", "pandas", "scikit-learn", "torch", "chronos"], operators=operators,
        memory=MemoryOpConfig(memory_processor="simple_memory", memory_op_kwargs={"only_plans": False, "include_buggy_nodes": False}),
        debug_memory=MemoryOpConfig(memory_processor="ancestral_memory", memory_op_kwargs={}), exp_name="chronos2_early_tta_native_evo",
        # AIRA's optional HTML exporter assumes an externally configured
        # logger output directory; journal.jsonl is the authoritative search
        # trace for this standalone experiment.
        execution_timeout=600, time_limit_secs=1200, export_search_results=False, checkpoint_path=str(out / "checkpoint"),
        use_test_score=False, use_complexity=False, max_llm_call_retries=1, num_islands=1, max_island_size=16,
        crossover_prob=0.4, migration_prob=0.0, initial_temp=0.8, final_temp=0.4, num_generations_till_migration=999,
        num_generations_till_crossover=2, few_shot={"improve": 1, "crossover": 2}, num_generations=5,
        individuals_per_generation=3, max_debug_time=600.0, max_debug_depth=2, fresh_draft_prob=0.25,
        max_wall_time_secs=1200.0, data_preview=False, experience={"enabled": True,
        "prompt_score_sanitization": {"enabled": False},
        "parent_selection": {"enabled": True, "weights": {"score": 1.0, "delta": 0.4, "novelty": 0.25}},
        "prompt_memory": {"enabled": True, "use_base_memory": True, "max_related_cards": 4,
                          "improve": {"ancestor_k": 3, "sibling_k": 3},
                          "crossover": {"ancestor_k": 2, "sibling_k": 2}}})
    return api["Evolutionary"](cfg, task_info=task_info), cfg


