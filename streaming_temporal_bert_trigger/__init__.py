"""Streaming Temporal BERT Trigger for causal TTA trigger decisions.

The package deliberately contains no OpenMLE, planner, or data-generation
logic.  It consumes only labels that have already been revealed.
"""

from .config import StreamingTemporalBERTConfig
from .features import FeedbackRecord, TriggerExample, TriggerFeatureBuilder
from .model import StreamingTemporalBERTTrigger, TriggerOutput
from .statistics_features import DEFAULT_STATISTICS_FEATURES, StatisticFeatureAdapter
from .streaming import StreamingFeedbackBuffer, StreamingTriggerEngine

__all__ = [
    "FeedbackRecord",
    "StreamingFeedbackBuffer",
    "StreamingTemporalBERTConfig",
    "StreamingTemporalBERTTrigger",
    "StreamingTriggerEngine",
    "StatisticFeatureAdapter",
    "DEFAULT_STATISTICS_FEATURES",
    "TriggerExample",
    "TriggerFeatureBuilder",
    "TriggerOutput",
]
