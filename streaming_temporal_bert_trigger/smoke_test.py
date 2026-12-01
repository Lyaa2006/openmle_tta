"""CPU/GPU-safe dummy test; it performs inference and checkpoint round-trip only."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .config import StreamingTemporalBERTConfig
from .features import FeedbackRecord, TriggerFeatureBuilder
from .model import StreamingTemporalBERTTrigger
from .streaming import StreamingTriggerEngine


def main() -> None:
    torch.manual_seed(7)
    config = StreamingTemporalBERTConfig()
    model = StreamingTemporalBERTTrigger(config).eval()
    assert 3_200_000 <= model.parameter_count <= 3_800_000, model.parameter_count
    builder = TriggerFeatureBuilder(config)
    engine = StreamingTriggerEngine(model, builder, threshold=0.5, device="cpu")
    start = 1_751_328_000  # 2025-07-01 UTC
    for step in range(12):
        target = 25.0 + (step % 5)
        prediction = target - 1.5
        decision = engine.observe_and_infer(FeedbackRecord(
            timestamp=start + step * 3600,
            horizon=24,
            label_delay=24,
            target=target,
            prediction=prediction,
            external_events=(float(step % 2), None, 0.25, 1.0),
        ), {"served_forecasts": float(step), "recent_error_alarm": 0.0})
    assert 0.0 <= decision.probability <= 1.0 and decision.observed_feedback == 12
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "trigger.pt"
        save_checkpoint(model, path, metadata={"dummy": True})
        restored, metadata = load_checkpoint(path)
        assert metadata == {"dummy": True}
        inputs = builder.build(engine.buffer.snapshot())
        before = model(**inputs).probability
        after = restored(**inputs).probability
        torch.testing.assert_close(before, after)
    print(f"PASS parameters={model.parameter_count} probability={decision.probability:.6f}")


if __name__ == "__main__":
    main()
