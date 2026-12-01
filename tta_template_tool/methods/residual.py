"""Residual calibration templates."""
from __future__ import annotations

import numpy as np
from .._registry import register
from ._common import masked_mean, masked_median, positive_int


@register("robust_residual", "Apply a shrunken per-channel, per-lead historical median residual.")
def robust_residual(context, *, window: int = 56, min_support: int = 3):
    """Robust location correction; unsupported cells fall back to zero correction.

    Common ``strength`` controls the fraction applied (default 0.5). Window
    counts completed forecast origins; it does not implicitly mean calendar days.
    """
    window = positive_int(window, "window"); minimum = positive_int(min_support, "min_support")
    median, count = masked_median(context["residual"][-window:], minimum)
    return median, {"supported_cells": int((count >= minimum).sum())}


@register("affine_residual", "Regularized per-channel, per-lead residual correction conditioned on the forecast.")
def affine_residual(context, *, window: int = 56, min_support: int = 3,
                    ridge_multiplier: float = 1.0, gain_clip: float = 0.5):
    """Fit an intercept and slope using completed forecast/label pairs.

    The ridge reference is the median positive per-cell prediction variance
    across the supplied channels. The same template can be applied selectively;
    supplying a different channel population can change that shared reference.
    """
    window = positive_int(window, "window"); minimum = positive_int(min_support, "min_support")
    if not np.isfinite(ridge_multiplier) or ridge_multiplier < 0 or not np.isfinite(gain_clip) or gain_clip < 0:
        raise ValueError("ridge_multiplier and gain_clip must be finite and nonnegative")
    p = context["past_predictions"][-window:]; r = context["residual"][-window:]
    valid = np.isfinite(r); count = valid.sum(axis=0); denom = np.maximum(count, 1)
    mp = np.where(valid, p, 0.0).sum(axis=0) / denom
    mr = np.where(valid, r, 0.0).sum(axis=0) / denom
    dx = p - mp; dy = r - mr
    variance = np.where(valid, dx * dx, 0.0).sum(axis=0) / denom
    covariance = np.where(valid, dx * dy, 0.0).sum(axis=0) / denom
    positive = variance[variance > 1e-8]; reference = float(np.median(positive)) if positive.size else 1.0
    divisor = variance + ridge_multiplier * reference
    slope = np.divide(covariance, divisor, out=np.zeros_like(covariance), where=divisor > 0)
    slope = np.clip(slope, -gain_clip, gain_clip)
    correction = np.where(count >= minimum, mr + slope * (context["current_forecast"] - mp), 0.0)
    return correction, {"supported_cells": int((count >= minimum).sum()), "ridge_reference": reference}


@register("periodic_residual", "Shrink a same-phase residual estimate toward its overall historical mean.",
          required_inputs=("past_phases", "current_phase"))
def periodic_residual(context, *, window: int = 168, min_support: int = 3,
                      phase_pseudocount: float = 12.0):
    """Use caller-supplied phase labels, such as weekday or operating cycle.

    ``past_phases`` has one entry per past origin; ``current_phase`` is a scalar
    known when the forecast is issued. Phase values are not inferred from data.
    """
    window = positive_int(window, "window"); minimum = positive_int(min_support, "min_support")
    if not np.isfinite(phase_pseudocount) or phase_pseudocount < 0:
        raise ValueError("phase_pseudocount must be finite and nonnegative")
    phases = np.asarray(context["past_phases"]); current_phase = np.asarray(context["current_phase"])
    if phases.shape != (len(context["residual"]),) or current_phase.size != 1:
        raise ValueError("past_phases must be [history] and current_phase a scalar")
    phases = phases[-window:]; r = context["residual"][-window:]
    mean, total = masked_mean(r, minimum); selected = phases == current_phase.reshape(()).item()
    if selected.any():
        phase_mean, count = masked_mean(r[selected], minimum)
        weight = np.divide(count, count + phase_pseudocount, out=np.zeros_like(count, dtype=float),
                           where=(count >= minimum) & ((count + phase_pseudocount) > 0))
        correction = mean + weight * (phase_mean - mean)
    else:
        count = np.zeros_like(total); correction = mean
    return correction, {"supported_cells": int((total >= minimum).sum()),
                        "matched_origins": int(selected.sum())}
