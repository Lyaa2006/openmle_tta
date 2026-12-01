"""Configuration for the standalone trigger model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class StreamingTemporalBERTConfig:
    """Architecture and feature dimensions.

    The default encoder is intentionally close to 3.5M parameters: four
    256-wide Transformer blocks dominate the parameter count, while the fixed
    positional table supports 1 CLS + 1 stream-state + 2 statistics + 1
    deployment token + 1024 feedback tokens.
    """

    max_feedback_tokens: int = 1024
    global_tokens: int = 1
    feedback_feature_dim: int = 18  # 14 base features + 4 optional event features
    global_feature_dim: int = 8
    statistics_feature_dim: int = 55
    statistics_tokens: int = 2
    deployment_vocab_size: int = 64
    hidden_size: int = 256
    num_attention_heads: int = 4
    ffn_size: int = 1024
    num_encoder_layers: int = 4
    dropout: float = 0.1
    attention_dropout: float = 0.1
    layer_norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.max_feedback_tokens <= 0:
            raise ValueError("max_feedback_tokens must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.feedback_feature_dim < 14:
            raise ValueError("feedback_feature_dim must reserve 14 base features")
        if self.global_feature_dim <= 0 or self.global_tokens != 1:
            raise ValueError("this architecture uses exactly one stream-state token")
        if self.statistics_feature_dim <= 0 or self.statistics_tokens <= 0:
            raise ValueError("statistics dimensions must be positive")
        if self.deployment_vocab_size <= 0:
            raise ValueError("deployment_vocab_size must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def sequence_length(self) -> int:
        return 1 + self.global_tokens + self.statistics_tokens + 1 + self.max_feedback_tokens

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "StreamingTemporalBERTConfig":
        return cls(**values)
