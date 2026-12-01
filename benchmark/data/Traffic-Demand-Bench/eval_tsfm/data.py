"""Load traffic tensors and build rolling-origin windows on the official test split."""

from __future__ import annotations

import calendar
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from eval_tsfm import protocol as proto
from eval_tsfm.protocol import DEMAND_MIN_HOURLY

ROOT = Path(os.environ.get("TRAFFIC_DATASET_ROOT", str(Path(__file__).resolve().parents[1] / "datasets")))

# 5-minute traffic: 12 / 288 / 864
HORIZONS_5MIN = {"1h": 12, "1d": 288, "3d": 864}
# official-style chronological holdout (flow 6:2:2, speed 7:1:2 -> last 20% test)
SPLIT = {
    "PEMS03": 0.8,
    "PEMS04": 0.8,
    "PEMS07": 0.8,
    "PEMS08": 0.8,
    "METR-LA": 0.8,
    "PEMS-BAY": 0.8,
}

DEMAND_ALIASES = {
    "NYCBIKE": "nycbike",
    "NYCTAXI": "NYCtaxi",
    "CHIBIKE": "chibike",
    "CHITAXI": "chitaxi",
    "BAYBIKE": "baybike",
    "BOSBIKE": "bosbike",
    "TORBIKE": "torbike",
}


# Calendar start used by OpenCity / ST-FM time features (literature + OpenCity loader).
FLOW_SPEED_START = {
    "PEMS03": "2018-09-01",
    "PEMS04": "2018-01-01",
    "PEMS07": "2017-05-01",
    "PEMS08": "2016-07-01",
    "METR-LA": "2012-03-01",
    "PEMS-BAY": "2017-01-01",
}


@dataclass
class TrafficSet:
    name: str
    data: np.ndarray  # (T, N) float32
    freq_min: int
    test_start: int
    test_end: int | None = None  # exclusive origin cap; None = until series end
    times: pd.DatetimeIndex | None = None
    active_idx: np.ndarray | None = None  # nodes kept for metrics; None = all
    train_start: int = 0
    val_start: int | None = None
    val_end: int | None = None  # exclusive; usually == test_start on demand

    @property
    def T(self) -> int:
        return int(self.data.shape[0])

    @property
    def N(self) -> int:
        return int(self.data.shape[1])

    @property
    def n_eval(self) -> int:
        if self.active_idx is None:
            return self.N
        return int(self.active_idx.size)

    def horizon_steps(self, tag: str) -> int:
        hours = {"1h": 1, "1d": 24, "3d": 72}[tag]
        steps = hours * 60 // self.freq_min
        if steps < 1:
            raise ValueError(f"{self.name}: horizon {tag} shorter than one step")
        return steps


def _flow_channel(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3:
        return arr[:, :, 0]
    return arr


def _parse_month(stem: str) -> tuple[int, int] | None:
    m = re.search(r"(20\d{2})[-_]?(\d{2})$", stem)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def test_hourly_mean(data: np.ndarray, test_start: int, test_end: int | None, freq_min: int) -> np.ndarray:
    """Mean usage per clock hour on the test interval, shape (N,)."""
    hi = test_end if test_end is not None else data.shape[0]
    sl = data[test_start:hi]
    sph = max(1, 60 // int(freq_min))
    t = (sl.shape[0] // sph) * sph
    if t <= 0:
        return sl.mean(axis=0) if sl.size else np.zeros(data.shape[1], dtype=np.float32)
    hourly = sl[:t].reshape(-1, sph, sl.shape[1]).sum(axis=1)
    return hourly.mean(axis=0)


def demand_active_idx(data: np.ndarray, test_start: int, test_end: int | None, freq_min: int) -> np.ndarray:
    mean_h = test_hourly_mean(data, test_start, test_end, freq_min)
    idx = np.flatnonzero(mean_h >= DEMAND_MIN_HOURLY)
    if idx.size == 0:
        raise ValueError("no demand node passes the test hourly-usage filter")
    return idx.astype(np.int64)


def _inflow(arr: np.ndarray) -> np.ndarray:
    """Keep inflow / pickup as the demand series (last axis = in/out)."""
    if arr.ndim >= 1 and arr.shape[-1] == 2:
        return arr[..., 0]
    return arr


def _load_demand(key: str) -> TrafficSet:
    folder = DEMAND_ALIASES[key]
    ddir = ROOT / "demand" / folder
    files = []
    for p in sorted(ddir.glob("*.npy")):
        if "副本" in p.name or "copy" in p.name.lower():
            continue
        ym = _parse_month(p.stem)
        if ym is None:
            continue
        files.append((ym, p))
    if not files:
        raise FileNotFoundError(f"no monthly npy under {ddir}")

    chunks = []
    index = []
    freq = 60
    for (year, month), path in files:
        raw = np.load(path)
        cal_days = calendar.monthrange(year, month)[1]
        if raw.ndim == 4:
            # nycbike (N, days, 24, 2) or NYCtaxi (N, days, 48, 2) -> hourly
            n_steps_day = int(raw.shape[2])
            days = min(int(raw.shape[1]), cal_days)
            sl = _inflow(raw[:, :days]).astype(np.float32)
            sl = sl.reshape(sl.shape[0], -1).T  # (days*H, N)
            if n_steps_day == 48:
                t = (sl.shape[0] // 2) * 2
                sl = sl[:t].reshape(-1, 2, sl.shape[1]).sum(axis=1)
                n_steps_day = 24
            freq = 24 * 60 // n_steps_day
        elif raw.ndim == 3:
            # (hours, N, 2) 744/672/720
            n_per_day = 24
            freq = 60
            take = cal_days * n_per_day
            sl = _inflow(raw[:take]).astype(np.float32)
        else:
            raise ValueError(f"{path}: unexpected shape {raw.shape}")
        start = pd.Timestamp(year=year, month=month, day=1)
        idx = pd.date_range(start, periods=sl.shape[0], freq=f"{freq}min")
        chunks.append(sl)
        index.append(idx)

    data = np.concatenate(chunks, axis=0)
    times = pd.DatetimeIndex(np.concatenate([ix.to_numpy() for ix in index]))
    if len(times) != data.shape[0]:
        times = pd.date_range(times[0], periods=data.shape[0], freq=f"{freq}min")
    train_lo = pd.Timestamp(proto.DEMAND_TRAIN_START)
    val_lo = pd.Timestamp(proto.DEMAND_VAL_START)
    lo = pd.Timestamp(proto.DEMAND_TEST_START)
    hi = pd.Timestamp(proto.DEMAND_TEST_END)
    train_start = int(np.searchsorted(times, train_lo, side="left"))
    val_start = int(np.searchsorted(times, val_lo, side="left"))
    test_start = int(np.searchsorted(times, lo, side="left"))
    test_end = int(np.searchsorted(times, hi, side="left"))
    data = np.nan_to_num(data, nan=0.0)
    active = demand_active_idx(data, test_start, test_end, freq)
    return TrafficSet(
        name=key,
        data=data.astype(np.float32),
        freq_min=freq,
        test_start=test_start,
        test_end=test_end,
        times=times,
        active_idx=active,
        train_start=train_start,
        val_start=val_start,
        val_end=test_start,
    )


def load_dataset(name: str) -> TrafficSet:
    raw_name = name
    name = name.upper().replace("_", "-")
    demand_key = name.replace("-", "")
    if demand_key in DEMAND_ALIASES or name in DEMAND_ALIASES:
        key = name if name in DEMAND_ALIASES else demand_key
        if key not in DEMAND_ALIASES:
            key = next(k for k in DEMAND_ALIASES if k.replace("-", "") == demand_key)
        return _load_demand(key)
    if name.startswith("PEMS0"):
        path = ROOT / "flow" / name / f"{name}.npz"
        raw = np.load(path)["data"]
        data = _flow_channel(raw).astype(np.float32)
        freq = 5
    elif name == "METR-LA":
        npz_path = ROOT / "speed" / "METR-LA" / "METR_LA.npz"
        if npz_path.exists():
            data = np.load(npz_path)["data"].astype(np.float32)
        else:
            store = pd.HDFStore(ROOT / "speed" / "METR-LA" / "metr-la.h5", "r")
            try:
                df = store["/df"]
            finally:
                store.close()
            data = df.to_numpy(dtype=np.float32)
        freq = 5
    elif name == "PEMS-BAY":
        z = np.load(ROOT / "speed" / "PEMS-BAY" / "PEMS_BAY.npz")
        data = z["data"].astype(np.float32)
        freq = 5
    else:
        raise KeyError(raw_name)

    data = np.nan_to_num(data, nan=0.0)
    test_start = int(data.shape[0] * SPLIT[name])
    val_len = max(1, int(test_start * 0.1))  # last 10% of pre-test as val
    val_start = test_start - val_len
    start = FLOW_SPEED_START.get(name)
    times = pd.date_range(start, periods=data.shape[0], freq=f"{freq}min") if start else None
    return TrafficSet(
        name=name,
        data=data,
        freq_min=freq,
        test_start=test_start,
        times=times,
        train_start=0,
        val_start=val_start,
        val_end=test_start,
    )


def make_origins(
    T: int,
    test_start: int,
    context: int,
    horizon: int,
    stride: int,
    max_windows: int = 0,
    test_end: int | None = None,
) -> list[int]:
    """Origins are the first future step. Context may reach into train.

    max_windows <= 0 keeps every stride origin (full test tile).
    """
    lo = max(test_start, context)
    hi = T - horizon
    if test_end is not None:
        hi = min(hi, test_end - 1)
    if lo > hi:
        return []
    origins = list(range(lo, hi + 1, stride))
    if max_windows and max_windows > 0 and len(origins) > max_windows:
        pick = np.linspace(0, len(origins) - 1, max_windows).astype(int)
        origins = [origins[i] for i in pick]
    return origins


def windows(ds: TrafficSet, context: int, horizon: int, origins: list[int]):
    """Yield (origin, ctx[N,C], tgt[N,H])."""
    x = ds.data
    for origin in origins:
        ctx = x[origin - context : origin].T  # (N, C)
        tgt = x[origin : origin + horizon].T  # (N, H)
        yield origin, ctx, tgt
