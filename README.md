# OpenMLE TTA: Trigger → Kev → Planner → OpenMLE-Evo

Research code for a causal time-series TTA workflow. The NYCBIKE replay passes trigger event evidence through the Experience Board / Kev retriever and direction planner into the **original OpenMLE-Evo evolutionary solver**. The vendored OpenMLE-Evo snapshot is from OpenRSI commit `71ae803a035d5e3b78c19fa49ed9f67d0550cbaa`; its licenses are under `vendor/OpenRSI-clean-71ae803`. The solver owns draft, improve, crossover, evaluation and search. The TTA wrapper provides a forecasting task and a bubblewrap sandbox.

## Current integration status

The existing replay consumes precomputed Trigger event records; it does **not** run the independent `streaming_temporal_bert_trigger` model to generate those events. Records must be generated externally using information available at each cutoff; the old oracle-assisted research sampler is not included. The planner requires a configured local Qwen model and nonempty retrieved evidence; otherwise it returns `disabled` or `no_evidence`. Kev needs an external runtime and weights. The replay reads the Experience Board but does not write new experience cards. Outer shadow scoring is research evaluation, not automatic deployment. The proposed revealed-label-guided iteration and automatic Board writing are not implemented here.

`tta_template_tool/` is an independent toolkit and is not called by the main workflow. Some templates fit sidecar models; inspect their contracts before use.

## External inputs and setup

Python 3.11–3.12; Linux with bubblewrap and a working isolated Python environment for candidate execution. Install `vendor/OpenRSI-clean-71ae803/OpenMLE-Evo` and its `third_party/aira-evo` dependencies as described in their own documentation, plus numpy and pandas. A separate compatible environment is required for the local Kev worker and for the optional Qwen planner. Supply model weights, data, events, forecast caches and Experience Board yourself; none are distributed here.

Set `DEEPSEEK_API_KEY` in the environment; see the native solver configuration for provider settings. Set `OPENMLE_TTA_SANDBOX_ENV` to an environment containing candidate dependencies and `OPENMLE_TTA_CHRONOS_CHECKPOINT` to a local Chronos-2 directory. Set `TRAFFIC_DATASET_ROOT` to the parent directory containing `nycbike`; `benchmark/data/Traffic-Demand-Bench/eval_tsfm/data.py` specifies the required dataset layout. Configure Kev with `KEV_RUNTIME_PATH`, `KEV_CHECKPOINT_PATH`, `KEV_MODEL_CACHE` and `KEV_LOCAL_PYTHON`. Configure the planner with `OPENMLE_TTA_DIRECTION_PLANNER=local_qwen`, `OPENMLE_TTA_PLANNER_PYTHON` and `OPENMLE_TTA_PLANNER_MODEL_PATH`; additional settings are documented in `search_improve/openworld_tta/direction_planner.py`.

The events JSONL must have an `event` integer, `cutoff_index` into the frozen cache, `cutoff_time`, and `pre_outcome_drift_summary`. The cache NPZ must contain `starts`, `predictions`, and JSON `metadata` with `active_node_indices`. See the loader for exact shapes and historical-window requirements. Run with paths outside the repository:

```sh
python scripts/run_nycbike_openmle_evo_tta.py \
  --selection /path/to/events.jsonl --event 1 \
  --cache /path/to/chronos2.npz --experience-board /path/to/board.jsonl \
  --output-dir /path/to/new-run --kev on --planner on
```

The replay is specific to the original NYCBIKE/24-hour cache and dataset layout; it is not a general-purpose data adapter. Do not include final-test outcomes in event records or Board cards used for search. Generated candidates run without network, with evaluation targets held by the evaluator; this does not itself prove every input's provenance or provide an independent evaluation of repeated searches.

## Development checks

```sh
python -m pytest tta_template_tool/tests
python scripts/run_nycbike_openmle_evo_tta.py --help
```
