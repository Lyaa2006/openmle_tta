"""Fixed-schema adapter between causal statistics and the Trigger encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .config import StreamingTemporalBERTConfig


# Only scale-robust, dataset-invariant scalar diagnostics are admitted.  Node
# and time arrays remain available for audit in the statistics tool but are not
# flattened into this model, whose node count may vary across datasets.
DEFAULT_STATISTICS_FEATURES: tuple[str, ...] = (
    "valid_fraction", "missing_fraction",
    "global_bias", "global_mae", "global_rmse", "global_std", "global_median_residual",
    "global_robust_scale", "global_outlier_fraction", "global_abs_error_q50",
    "global_abs_error_q90", "global_abs_error_q95", "global_abs_error_q99",
    "global_symmetric_mape", "global_relative_abs_error",
    "rolling_6_mae", "rolling_6_bias", "rolling_6_rmse", "rolling_6_outlier_fraction",
    "rolling_6_mae_change", "rolling_6_mae_ratio",
    "rolling_24_mae", "rolling_24_bias", "rolling_24_rmse", "rolling_24_outlier_fraction",
    "rolling_24_mae_change", "rolling_24_mae_ratio",
    "rolling_168_mae", "rolling_168_bias", "rolling_168_rmse", "rolling_168_outlier_fraction",
    "rolling_168_mae_change", "rolling_168_mae_ratio",
    "mae_autocorr_lag_1", "mae_autocorr_lag_6", "mae_autocorr_lag_24",
    "bias_autocorr_lag_1", "bias_autocorr_lag_6", "bias_autocorr_lag_24",
    "temporal_mae_trend", "temporal_bias_trend",
    "spatial_graph_available", "moran_i", "laplacian_residual_energy",
    "spatial_hotspot_edge_fraction", "local_moran_abs_mean", "node_mae_std", "node_mae_gini",
    "node_mae_top10_share", "node_bias_hotspot_fraction",
    "horizon_mean", "horizon_std", "label_delay_mean", "label_delay_std",
    "exogenous_max_abs_error_correlation",
)


def _feature_map(snapshot: Any) -> Mapping[str, float]:
    if snapshot is None:
        return {}
    if isinstance(snapshot, Mapping):
        return snapshot
    features = getattr(snapshot, "features", None)
    if isinstance(features, Mapping):
        return features
    raise TypeError("statistics must be a feature mapping or StatisticsSnapshot")


@dataclass(frozen=True)
class StatisticFeatureAdapter:
    """Map a :mod:`spatiotemporal_statistics` snapshot into a stable vector."""

    feature_names: tuple[str, ...] = DEFAULT_STATISTICS_FEATURES

    def __post_init__(self) -> None:
        if not self.feature_names or len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be a non-empty unique sequence")

    def validate_config(self, config: StreamingTemporalBERTConfig) -> None:
        if len(self.feature_names) != config.statistics_feature_dim:
            raise ValueError("statistics_feature_dim must equal the adapter schema length")

    def encode(self, snapshot: Any, *, device: torch.device | str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        features = _feature_map(snapshot)
        values = np.zeros(len(self.feature_names), dtype=np.float32)
        mask = np.zeros(len(self.feature_names), dtype=bool)
        for index, name in enumerate(self.feature_names):
            value = features.get(name)
            if value is not None and np.isfinite(value):
                values[index], mask[index] = float(value), True
        return (torch.tensor(values[None, :], dtype=torch.float32, device=device),
                torch.tensor(mask[None, :], dtype=torch.bool, device=device))

    def fit_robust_normalizer(self, snapshots: Sequence[Any], *, floor: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
        """Fit median/MAD normalization on *training-cutoff* snapshots only."""
        if not snapshots or floor <= 0:
            raise ValueError("non-empty snapshots and a positive floor are required")
        rows, masks = zip(*(self.encode(item) for item in snapshots))
        values = torch.cat(rows).numpy()
        valid = torch.cat(masks).numpy()
        center = np.zeros(len(self.feature_names), dtype=np.float32)
        scale = np.ones(len(self.feature_names), dtype=np.float32)
        for index in range(len(self.feature_names)):
            column = values[valid[:, index], index]
            if len(column):
                median = np.median(column)
                center[index] = median
                scale[index] = max(1.4826 * np.median(np.abs(column - median)), floor)
        return torch.tensor(center), torch.tensor(scale)
