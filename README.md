# OpenMLE TTA

Research workflow for time-series test-time adaptation: `Trigger event → Kev / Experience Board → Planner → native OpenMLE-Evo → causal task evaluator`. This repository does not contain datasets, model weights, forecast caches, credentials or experiment results.

For a trigger-driven online adapter with revealed-label feedback and local publication, see [docs/online_tta.md](docs/online_tta.md).

## Repository layout

- `openmle_tta/`: NYCBIKE entry point (`run_nycbike.py`), native Evo task and solver adapter (`evo_adapter.py`), Planner adapter, and Kev/Qwen workers. This is the starting point for experiments.
- `search_improve/openworld_tta/`: Experience Board retrieval, Planner contracts, and causal covariate support used by the entry point.
- `streaming_temporal_bert_trigger/`: independent streaming Trigger model. It is not wired to the replay entry point yet.
- `tta_template_tool/`: standalone TTA templates; not imported by the main workflow.
- `benchmark/data/Traffic-Demand-Bench/eval_tsfm/`: dataset loader code only; the data is external.
- `vendor/OpenRSI-clean-71ae803/`: OpenMLE-Evo snapshot from commit `71ae803a035d5e3b78c19fa49ed9f67d0550cbaa`, including the upstream AIRA-Evo engine and its licenses.
- `tests/`: integration checks for our adapter.

## Native Evo and TTA adapter

The adapter loads the upstream NatureBench Evo operator templates and search profile. Search guidance and evolutionary parameters remain upstream defaults. It replaces benchmark-specific paths and score-direction wording that conflict with our task: the generated program must implement `adapt(...)`, and the evaluator minimizes normalized MAE. It injects the task contract, pre-outcome Trigger/Kev/Planner context, and evaluator feedback. The adapter also configures the API endpoint, disables the native data preview because this task does not expose an interpreter working directory, and bounds wall time, execution and debug time. The evaluator runs generated code in a networkless bubblewrap sandbox. The upstream source files are not edited. The current historical search window is retrospective: the pre-cutoff full-history and annual-ledger inputs can overlap its validation period. Its score is therefore not a strictly causal walk-forward estimate. The post-cutoff outer shadow remains separate from search.

Current entry point reads precomputed Trigger events; it does not run the streaming Trigger model. Kev and Planner need separately configured model environments, and Planner returns `no_evidence` when retrieval is empty. The entry point reads the external Experience Board; it does not write new cards. Search repeatedly scores a historical development window, so its fitness is not independent confirmation. Outer shadow scoring is research evaluation, not automatic deployment. Revealed-label-guided iteration and automatic Board writing have not yet been implemented.

## Run

Use Linux, Python 3.11–3.12, bubblewrap, and the dependencies in `vendor/OpenRSI-clean-71ae803/OpenMLE-Evo` and `third_party/aira-evo`. Supply a compatible external Python sandbox environment, Chronos-2 checkpoint, NYCBIKE dataset, frozen forecast cache, causal event JSONL and Board. Configure credentials through environment variables, never committed files.

- `DEEPSEEK_API_KEY`; optionally `DEEPSEEK_MODEL` and `DEEPSEEK_BASE_URL`.
- `OPENMLE_TTA_SANDBOX_ENV` and `OPENMLE_TTA_CHRONOS_CHECKPOINT` for the candidate sandbox.
- `TRAFFIC_DATASET_ROOT`: directory containing `nycbike`, using the layout required by `eval_tsfm/data.py`.
- `KEV_RUNTIME_PATH`, `KEV_CHECKPOINT_PATH`, `KEV_MODEL_CACHE`, `KEV_LOCAL_PYTHON` for the local Kev worker.
- `OPENMLE_TTA_DIRECTION_PLANNER=local_qwen`, `OPENMLE_TTA_PLANNER_PYTHON`, `OPENMLE_TTA_PLANNER_MODEL_PATH` for Planner; see `direction_planner.py` for further options.

Events JSONL requires `event`, `cutoff_index`, `cutoff_time` and `pre_outcome_drift_summary`. The NPZ cache requires `starts`, `predictions` and JSON `metadata` with `active_node_indices`. See `load_payload` for the complete NYCBIKE-specific shape and history requirements. Use only event evidence available at the cutoff.

```sh
python -m openmle_tta.run_nycbike \
  --selection /path/to/events.jsonl --event 1 \
  --cache /path/to/chronos2.npz --experience-board /path/to/board.jsonl \
  --output-dir /path/to/new-run --kev on --planner on
```

## Checks

```sh
python -m unittest discover -s tests -v
python -m openmle_tta.run_nycbike --help
python -m pytest tta_template_tool/tests
```
