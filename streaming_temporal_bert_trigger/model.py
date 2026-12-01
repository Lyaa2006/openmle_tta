"""Four-layer BERT-style encoder used only for trigger inference."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .config import StreamingTemporalBERTConfig


@dataclass
class TriggerOutput:
    logits: torch.Tensor
    probability: torch.Tensor


class StreamingTemporalBERTTrigger(nn.Module):
    """Bidirectional encoder over a strictly causal history buffer.

    BERT attention is bidirectional *within already revealed feedback*. It
    never receives a future label; causal ordering is enforced by the caller's
    streaming buffer and its left-padded validity mask.  The model receives
    every retained feedback token directly; it has no redundant summary path.
    """

    def __init__(self, config: StreamingTemporalBERTConfig | None = None) -> None:
        super().__init__()
        self.config = config or StreamingTemporalBERTConfig()
        c = self.config
        self.feedback_projection = nn.Linear(c.feedback_feature_dim, c.hidden_size)
        self.global_projection = nn.Linear(c.global_feature_dim, c.hidden_size)
        self.statistics_encoder = nn.Sequential(
            nn.Linear(2 * c.statistics_feature_dim, c.hidden_size), nn.GELU(),
            nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps),
            nn.Linear(c.hidden_size, c.statistics_tokens * c.hidden_size),
        )
        self.deployment_embedding = nn.Embedding(c.deployment_vocab_size, c.hidden_size)
        self.register_buffer("statistics_center", torch.zeros(c.statistics_feature_dim), persistent=True)
        self.register_buffer("statistics_scale", torch.ones(c.statistics_feature_dim), persistent=True)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, c.hidden_size))
        self.position_embedding = nn.Embedding(c.sequence_length, c.hidden_size)
        self.token_type_embedding = nn.Embedding(5, c.hidden_size)  # CLS/stream/statistics/deployment/feedback
        self.input_norm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.input_dropout = nn.Dropout(c.dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=c.hidden_size,
            nhead=c.num_attention_heads,
            dim_feedforward=c.ffn_size,
            dropout=c.dropout,
            activation="gelu",
            layer_norm_eps=c.layer_norm_eps,
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=c.num_encoder_layers, enable_nested_tensor=False)
        self.classifier = nn.Sequential(
            nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps),
            nn.Linear(c.hidden_size, c.hidden_size),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.hidden_size, 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.token_type_embedding.weight, mean=0.0, std=0.02)

    def set_statistics_normalization(self, center: torch.Tensor, scale: torch.Tensor) -> None:
        """Install a normalizer fitted only on pre-cutoff training snapshots."""
        c = self.config
        if center.shape != (c.statistics_feature_dim,) or scale.shape != center.shape:
            raise ValueError("statistics normalization has wrong feature dimension")
        if not torch.isfinite(center).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("statistics normalization must be finite with positive scale")
        self.statistics_center.copy_(center.to(self.statistics_center))
        self.statistics_scale.copy_(scale.to(self.statistics_scale))

    def forward(self, feedback_values: torch.Tensor, feedback_mask: torch.Tensor, global_state: torch.Tensor,
                statistics_values: torch.Tensor | None = None, statistics_mask: torch.Tensor | None = None,
                deployment_id: torch.Tensor | None = None, *, return_dict: bool = True) -> TriggerOutput | torch.Tensor:
        c = self.config
        if feedback_values.ndim != 3 or feedback_mask.dtype != torch.bool:
            raise ValueError("feedback_values must be rank-3 and feedback_mask must be bool")
        batch = feedback_values.shape[0]
        if global_state.shape != (batch, c.global_tokens, c.global_feature_dim):
            raise ValueError(f"global_state must be [B,{c.global_tokens},{c.global_feature_dim}]")
        if feedback_values.shape[1:] != (c.max_feedback_tokens, c.feedback_feature_dim):
            raise ValueError(f"feedback_values must be [B,{c.max_feedback_tokens},{c.feedback_feature_dim}]")
        if feedback_mask.shape != (batch, c.max_feedback_tokens):
            raise ValueError("feedback_mask must be [B, max_feedback_tokens]")
        if statistics_values is None:
            statistics_values = torch.zeros((batch, c.statistics_feature_dim), dtype=feedback_values.dtype, device=feedback_values.device)
        if statistics_mask is None:
            statistics_mask = torch.zeros((batch, c.statistics_feature_dim), dtype=torch.bool, device=feedback_values.device)
        if statistics_values.shape != (batch, c.statistics_feature_dim) or statistics_mask.shape != statistics_values.shape:
            raise ValueError("statistics values/mask must be [B, statistics_feature_dim]")
        if statistics_mask.dtype != torch.bool:
            raise ValueError("statistics_mask must be bool")
        if deployment_id is None:
            deployment_id = torch.zeros(batch, dtype=torch.long, device=feedback_values.device)
        if deployment_id.shape != (batch,) or (deployment_id < 0).any() or (deployment_id >= c.deployment_vocab_size).any():
            raise ValueError("deployment_id must be valid [B] indices")
        cls = self.cls_token.expand(batch, -1, -1)
        normalized_statistics = ((statistics_values - self.statistics_center) / self.statistics_scale).clamp(-8.0, 8.0)
        normalized_statistics = torch.where(statistics_mask, normalized_statistics, torch.zeros_like(normalized_statistics))
        statistics_input = torch.cat([normalized_statistics, statistics_mask.to(normalized_statistics.dtype)], dim=-1)
        statistics_tokens = self.statistics_encoder(statistics_input).reshape(batch, c.statistics_tokens, c.hidden_size)
        deployment_token = self.deployment_embedding(deployment_id).unsqueeze(1)
        pieces = [cls, self.global_projection(global_state), statistics_tokens, deployment_token, self.feedback_projection(feedback_values)]
        embeddings = torch.cat(pieces, dim=1)
        valid = torch.cat([
            torch.ones((batch, 1 + c.global_tokens), dtype=torch.bool, device=feedback_values.device),
            torch.ones((batch, c.statistics_tokens + 1), dtype=torch.bool, device=feedback_values.device),
            feedback_mask,
        ], dim=1)
        positions = torch.arange(c.sequence_length, device=feedback_values.device).unsqueeze(0)
        type_ids = torch.cat([
            torch.zeros(1, dtype=torch.long, device=feedback_values.device),
            torch.ones(c.global_tokens, dtype=torch.long, device=feedback_values.device),
            torch.full((c.statistics_tokens,), 2, dtype=torch.long, device=feedback_values.device),
            torch.full((1,), 3, dtype=torch.long, device=feedback_values.device),
            torch.full((c.max_feedback_tokens,), 4, dtype=torch.long, device=feedback_values.device),
        ]).unsqueeze(0)
        hidden = self.input_dropout(self.input_norm(embeddings + self.position_embedding(positions) + self.token_type_embedding(type_ids)))
        encoded = self.encoder(hidden, src_key_padding_mask=~valid)
        logits = self.classifier(encoded[:, 0]).squeeze(-1)
        if not return_dict:
            return logits
        return TriggerOutput(logits=logits, probability=torch.sigmoid(logits))

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
