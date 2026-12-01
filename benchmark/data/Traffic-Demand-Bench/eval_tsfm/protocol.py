"""Shared eval protocol for flow / speed / demand.

Horizons: 1h / 1d / 3d (physical time).

Lookback depends on who trains the model:
  - We train it (ST-NN / DLinear / iTransformer / Last / WeeklyHA):
      TS: 256 / 512 / 1024 / 2048 steps
      ST: past 1 / 7 / 14 days
  - Official zero-shot foundation weights (Chronos / TimesFM / TiRex / OpenCity):
      use the long official context grid 2048 / 8192 / 15360,
      clamped to that checkpoint's max. Goal is best forecast, not a short-context match.

Windowing tiles the *entire* official test interval. Do not linspace-subsample.
Stride is the origin spacing, not the forecast length:
  1h -> 1 hour   (every hour in test)
  1d -> 1 day    (one origin per day)
  3d -> 1 day    (one origin per day)
"""

from __future__ import annotations

# Models we train ourselves
TRAIN_TS_CONTEXTS = [256, 512, 1024, 2048]
ST_LOOKBACKS = ["1d", "7d", "14d"]
# Zero-shot foundation checkpoints (clamped per MODEL_CAPS)
FM_CONTEXTS = [2048, 8192, 15360]
CONTEXTS = FM_CONTEXTS
HORIZONS = ["1h", "1d", "3d"]

# last 20% chronological holdout (flow 6:2:2, speed 7:1:2)
FLOW_DATASETS = ["PEMS08", "PEMS04", "PEMS03", "PEMS07"]
SPEED_DATASETS = ["METR-LA", "PEMS-BAY"]
DEMAND_DATASETS = [
    "NYCBIKE",
    "NYCTAXI",
    "CHIBIKE",
    "CHITAXI",
    "BAYBIKE",
    "BOSBIKE",
    "TORBIKE",
]
# Demand ST / TS experts: train 2021–2022, last calendar month of train = val.
# Test is the same 2023 H1 window as the TSFM zero-shot eval.
DEMAND_TRAIN_START = "2021-01-01"
DEMAND_VAL_START = "2022-12-01"  # last month of the 2021–2022 train years
DEMAND_TEST_START = "2023-01-01"
DEMAND_TEST_END = "2023-07-01"  # exclusive: Jan–Jun 2023
# Drop demand zones whose test-split mean hourly usage is below this.
DEMAND_MIN_HOURLY = 1.0
# First-wave ST-NN: conv + attention only. No RNN / HimNet.
ST_P0_MODELS = ["STGCN", "GWNet", "STAEformer", "PatchSTG"]

MODEL_CAPS = {
    "Last": 10**9,
    "WeeklyHA": 10**9,
    "Chronos-2": 8192,
    "Chronos-2-Synth": 8192,  # synthetic-only; no real PeMS in pretrain
    "TimesFM-3": 15360,
    "TiRex-2": 2048,  # released yaml / RoPE; paper mentions 8192 post-train
    "TiRex-2-g": 2048,  # GiftEval-decontaminated; drops LOTSA PEMS / LOS_LOOP
    "Toto-2.0-2.5B": 16384,
    "TabPFN-TS": 4096,  # synthetic tabular pretrain; local TabPFN-TS-3
    "OpenCity-Plus": 288,  # official 1-day window at 5 min; resampled at coarser freq
}


def stride_steps(horizon_steps: int, freq_min: int) -> int:
    """Origin spacing in steps. 1d and 3d both use 1 day; only 1h is hourly."""
    hours = horizon_steps * freq_min / 60.0
    if hours <= 1:
        phys_min = 60
    else:
        phys_min = 1440  # 1 day for both 1d and 3d
    return max(1, phys_min // freq_min)


def lookback_steps(tag: str, freq_min: int) -> int:
    """Physical ST lookback in steps: 1d / 7d / 14d."""
    days = {"1d": 1, "7d": 7, "14d": 14}[tag]
    steps = days * 24 * 60 // freq_min
    if steps < 1:
        raise ValueError(f"lookback {tag} shorter than one step at {freq_min}min")
    return steps


def clamp_context(requested: int, model_max: int) -> int:
    return min(int(requested), int(model_max))


def official_fm_context(model_name: str) -> int:
    """Longest official context for a zero-shot foundation checkpoint.

    TSFM lookback is the checkpoint cap, not the short trained-TS grid.
    Longer context is used when the official weights allow it.
    """
    return int(MODEL_CAPS[model_name])


def apply_setting(name: str) -> str:
    """Mutate demand calendar splits. data.py must read these via this module."""
    global DEMAND_TRAIN_START, DEMAND_VAL_START, DEMAND_TEST_START, DEMAND_TEST_END
    key = str(name).strip().lower()
    if key in {"legacy", "2023h1", "cal-2023"}:
        DEMAND_TRAIN_START = "2021-01-01"
        DEMAND_VAL_START = "2022-12-01"
        DEMAND_TEST_START = "2023-01-01"
        DEMAND_TEST_END = "2023-07-01"
        return "legacy"
    if key in {"a", "post-covid", "post"}:
        DEMAND_TRAIN_START = "2021-01-01"
        DEMAND_VAL_START = "2025-06-01"
        DEMAND_TEST_START = "2025-07-01"
        DEMAND_TEST_END = "2026-01-01"
        return "A"
    if key in {"b", "pre-covid", "pre"}:
        DEMAND_TRAIN_START = "1900-01-01"
        DEMAND_VAL_START = "2025-06-01"
        DEMAND_TEST_START = "2025-07-01"
        DEMAND_TEST_END = "2026-01-01"
        return "B"
    raise KeyError(f"unknown setting {name!r}; use legacy | A | B")


def derive_seed(base: int, *parts: object) -> int:
    """Stable per-cell seed so skipping earlier jobs does not change later ones."""
    import hashlib

    raw = "|".join([str(int(base)), *[str(p) for p in parts]])
    return int(hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8], 16)


def set_seed(seed: int) -> None:
    import os
    import random

    import numpy as np
    import torch

    seed = int(seed) % (2**31)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        pass


def rng_state() -> dict:
    import random

    import numpy as np
    import torch

    out = {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def _cpu_byte_tensor(value):
    import torch

    if value is None:
        return None
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    value = value.detach().to("cpu").contiguous()
    if value.dtype != torch.uint8:
        value = value.to(torch.uint8)
    return value


def load_rng_state(blob: dict | None) -> None:
    if not blob:
        return
    import random

    import numpy as np
    import torch

    try:
        if blob.get("py") is not None:
            random.setstate(blob["py"])
        if blob.get("np") is not None:
            np.random.set_state(blob["np"])
        if blob.get("torch") is not None:
            torch.set_rng_state(_cpu_byte_tensor(blob["torch"]))
        if blob.get("cuda") is not None and torch.cuda.is_available():
            cuda_blob = blob["cuda"]
            if isinstance(cuda_blob, (list, tuple)):
                torch.cuda.set_rng_state_all([_cpu_byte_tensor(s) for s in cuda_blob])
            else:
                torch.cuda.set_rng_state(_cpu_byte_tensor(cuda_blob))
    except Exception as exc:
        print(f"    skip broken rng state: {exc}", flush=True)
