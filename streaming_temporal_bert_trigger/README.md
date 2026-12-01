# Streaming Temporal BERT Trigger

Standalone PyTorch trigger classifier for causal test-time adaptation (TTA). It
decides whether a later OpenMLE improvement workflow should be triggered; this
package does **not** invoke OpenMLE, a planner, a rollout generator, or online
weight updates.

## Architecture

`StreamingTemporalBERTTrigger` is a 4-layer Transformer encoder with hidden
size 256, 4 heads, and FFN size 1024. Default parameter count is approximately
3.7M. Its fixed input layout is:

```text
[CLS] + 1 stream-state token + 2 statistics tokens + 1 deployment token + 1024 feedback tokens
```

Feedback is left-padded, so the most recent revealed observations are always at
the right edge. A feedback token contains residual, target, prediction,
horizon, label delay, hour/day-of-week features, irregular-time delta, missing
value indicators, and four configurable external-event values. No token is
duplicated as a summary: all 1024 retained records enter the encoder directly.

The two statistics tokens are a separate MLP encoding of the fixed 55-feature
schema in `DEFAULT_STATISTICS_FEATURES`. It is designed for scalar outputs of
`spatiotemporal_statistics` (rolling error shifts, spatial autocorrelation,
hotspots, concentration, horizon/delay, and so on); variable-length node or
time arrays are deliberately not flattened into the model.

## Causal streaming semantics

Only call `observe_and_infer` after a label has been revealed. It appends one
record to a bounded 1024-record buffer and runs inference again with frozen
weights. BERT attention is bidirectional across that already-observed history;
it is not allowed to see future labels.

```python
from streaming_temporal_bert_trigger import (
    FeedbackRecord, StreamingTemporalBERTConfig, StreamingTemporalBERTTrigger,
    StreamingTriggerEngine, TriggerFeatureBuilder,
)

cfg = StreamingTemporalBERTConfig()
model = StreamingTemporalBERTTrigger(cfg).eval()
engine = StreamingTriggerEngine(model, TriggerFeatureBuilder(cfg), threshold=0.7)
decision = engine.observe_and_infer(FeedbackRecord(
    timestamp=1_751_328_000, horizon=24, label_delay=24,
    target=42.0, prediction=38.0, external_events=(0.0, 1.0, 0.0, 0.0),
))
print(decision.probability, decision.trigger)
```

## Spatial-statistics fusion

Give the streaming engine an independent `SpatialTemporalStatistics` instance,
then supply a causal `FeedbackWindow` whenever labels are revealed. The engine
computes its `StatisticsSnapshot` and encodes only its fixed scalar schema.
The raw feedback record and the statistics window may use different
granularities: e.g. one raw token for an aggregate reveal event and a `[time,
node]` NYCBike matrix for spatial statistics.

```python
from spatiotemporal_statistics import FeedbackWindow, SpatialTemporalStatistics

engine = StreamingTriggerEngine(
    model, TriggerFeatureBuilder(cfg), deployment_id=3,
    statistics_tool=SpatialTemporalStatistics(),
)
decision = engine.observe_and_infer(
    record=FeedbackRecord(timestamp=now, horizon=24, label_delay=24,
                          target=event_target, prediction=event_prediction),
    statistics_window=FeedbackWindow(
        target=revealed_targets, prediction=frozen_predictions,
        valid_mask=revealed_mask, coordinates=station_coordinates,
    ),
)
```

`deployment_id` is a learned categorical token. Call
`engine.set_deployment(new_id)` after switching the forecast parent; it clears
the old feedback by default so incomparable residual distributions do not mix.

Before actual training, fit the statistics adapter only on training-cutoff
snapshots, then install its robust median/MAD normalizer:

```python
adapter = engine.builder.statistics_adapter
center, scale = adapter.fit_robust_normalizer(training_snapshots)
model.set_statistics_normalization(center, scale)
```

## Batch training interface (not invoked by this component)

Use `TriggerExample`, `TriggerDataset`, `collate_trigger_examples`, and
`TriggerTrainer.train_epoch`. `TriggerExample` accepts both `statistics=` and
`deployment_id=`. These interfaces implement weighted BCE-with-logits over
caller-provided labels. The caller must generate labels from a causal protocol.
`supervision.py` only declares the future counterfactual-rollout contract; it
does not generate data.

## Checkpoint and smoke test

```bash
/home/lyaa/miniconda3/envs/horizon-tslib/bin/python -m streaming_temporal_bert_trigger.smoke_test
```

`checkpoint.save_checkpoint` stores config, state dict, and metadata;
`checkpoint.load_checkpoint` reconstructs the model on a requested device.
