# Triggered online TTA

This workflow accepts an external Trigger decision, searches against the last
seven fully revealed historical forecast horizons, and immediately publishes
the best candidate **to a local adapter registry** if it improves the current
adapter's historical MAE. Every search starts from the frozen base forecast,
not the previous adapter code; the deployed adapter is evaluated solely for
the publication comparison. It then waits for the next Trigger event. It does
not deploy a service or automatically intercept a forecaster: the consuming
forecast service must call `apply_active` or the `predict` command below.

The seven windows are reused for evolutionary search and candidate selection.
The publication gate is therefore adaptive search fitness, **not independent
confirmation**. `--min-relative-gain` is configurable (default 0; strict MAE
improvement is still required). Failure to find a valid improvement preserves
the existing adapter. A missing active adapter means unmodified base forecasts.
Search and adapter inference run generated code in a networkless bubblewrap
sandbox, with no API key or evaluation labels mounted into the sandbox.

## Forecast ledger contract

The producer supplies a single NPZ, refreshed atomically as forecasts and
labels arrive. Dataset-specific ingestion is the producer's responsibility.
The common interface supports any dataset and any positive horizon length:

* `predictions`: finite frozen forecasts shaped `[origin, ..., horizon]`.
* `targets`: matching shape; use NaN for missing targets.
* `valid_mask`: optional boolean array of the same shape. A true entry must
  have a finite target. Without it, finite targets define the mask.
* `issue_times`: strictly increasing, unique `datetime64` UTC timestamps.
* `label_available_at`: UTC timestamp for each origin when its **whole**
  horizon became available, including reporting delay. An unavailable row
  can be omitted, or use a future sentinel and an all-false target mask.
  Availability may not be earlier than issue time plus horizon duration.
* `metadata`: JSON scalar with `dataset_id`, `model_id`, `layout_id`,
  `frequency_seconds`, `protocol`, and optional `protocol_options`. Model ID
  must change when the base model changes; layout ID must change whenever
  channel order or semantics change. These, the dataset, protocol, frequency,
  feature shape and horizon scope the registry so incompatible models cannot
  reuse an adapter.

Example for a 24-hour forecast, with fully revealed labels and no delay:

```python
import json, numpy as np

np.savez_compressed('ledger.npz',
    predictions=forecasts,          # [origins, channels, 24]
    targets=observations,           # same shape
    valid_mask=observation_mask,    # same shape, boolean
    issue_times=issue_times,        # datetime64, UTC
    label_available_at=issue_times + np.timedelta64(24, 'h'),
    metadata=json.dumps({'dataset_id':'my-data', 'model_id':'chronos2-v1',
        'layout_id':'channels-v1', 'frequency_seconds':3600, 'protocol':'traffic'}))
```

The code checks timestamps and masks but cannot independently prove that a
provider's availability timestamps or frozen forecasts are truthful. The
caller must use the data provider's real arrival times and correct split,
channel order, forecasts and target mask. Never populate future availability
times with values earlier than actual label arrival.

At a trigger cutoff the selector walks backward over the latest seven mature,
non-overlapping forecast horizons by default. `--allow-overlap` instead uses
the latest seven mature origins when that matches the dataset's protocol.
For each historical feedback origin it separately builds training data using
only windows whose labels were available **by that origin**. This prevents a
candidate from training on labels that arrived later. The default maximum
history is 56 windows; `--min-history` and `--history-windows` are adjustable.

## Metric adapters

The `protocol` field chooses `mae`, `traffic`, `airquality` or `eia930`.
Traffic returns MAE, RMSE and the benchmark MAPE threshold; AirQuality uses
the supplied target mask, physical-scale MAE/MSE and its `abs(y)+0.1` MAPE,
including per-pollutant metrics. AirQuality arrays default to
`[origin, station, pollutant, horizon]`, adjustable via `pollutant_axis` and
`pollutants` options. EIA supports raw MAE/MSE and optional `train_std` and
`seasonal_scale` for normalized MAE/MSE and daily-naive MASE. If either scale
is supplied, `scales_available_at` must be at or before the Trigger cutoff;
the producer must compute it using only information available at that time.
The default optimization and publication metric is raw MAE.

For another dataset, set `protocol` to `your_module:factory`. The factory is
called with `protocol_options` and returns an object implementing
`score(prediction, target, mask) -> dict`; the dict must include finite `mae`.
The producer or plugin must implement the exact official dataset conventions.
Install the module on the host Python path. Metric plugins run in the trusted
host process, so only use trusted plugins.

## Running

Set `DEEPSEEK_API_KEY`, optionally `DEEPSEEK_BASE_URL` / `DEEPSEEK_MODEL`, and
`OPENMLE_TTA_SANDBOX_ENV` to a Linux Python environment containing NumPy and any
libraries candidates are allowed to use. Linux bubblewrap must permit user and
network namespaces. The vendored Evo dependencies are required in the host.

```sh
python -m openmle_tta.run_online events --ledger /data/ledger.npz \
  --registry /var/lib/my-tta --events - --max-seconds 1200
```

The process reads one JSON object per line on stdin and reloads the ledger for
each event. For example:

```json
{"event_id":"alarm-42","cutoff_time":"2026-01-10T00:00:00Z","trigger":true}
```

The existing `openmle.ts_tta_stage.v2` envelope with
`trigger_state.should_search` and `event.event_id` / `event.cutoff_time` is
also accepted. A false Trigger is a no-op. Event IDs must be stable and
unique per scope: completed events are idempotent, concurrent searches for one
scope are serialized, and inference continues to read the previous active
adapter while a search runs. To connect the existing Python streaming engine,
`process_decision(engine, feedback_record, cutoff_time=actual_arrival_time,
event_id=..., ledger=..., registry_dir=...)` calls `observe_and_infer` then
routes the decision. The caller supplies the actual arrival time, not merely
the target observation timestamp.

The serving process can call `apply_active(ledger, registry_dir, issue_time,
forecast)` with a finite `[1,...,horizon]` forecast; it returns a prediction and
version metadata. The input ledger must contain the most recent revealed
labels. Alternatively:

```sh
python -m openmle_tta.run_online predict --ledger /data/ledger.npz \
  --registry /var/lib/my-tta --issue-time 2026-01-10T01:00:00Z \
  --forecast /data/current_forecast.npy --output /data/adapted_forecast.npy
```

The output is an ordinary NumPy `.npy` array. Adapters cannot be used retroactively before
their publication time. `active.json` points to a content-addressed code
artifact; `events/<event-hash>/result.json` contains the cutoff, the selected
historical origins, metric feedback, publication decision and search errors.
