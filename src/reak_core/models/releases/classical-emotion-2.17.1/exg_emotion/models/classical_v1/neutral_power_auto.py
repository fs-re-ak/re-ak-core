"""Recording-level Neutral power-offset Auto (inference subset).

Power-domain EQ: target_P = max(P + o, eps). Gains stay at 0 for Auto.
Bundled into classical-emotion releases that enable ``neutral_power_auto``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

ScoreFn = Callable[[list[np.ndarray]], tuple[list[str], np.ndarray]]

ALGORITHM_VERSION = "rms_baseline_auto_v1"
EPS_P = 1e-12
EPS_AMP = 1e-12

CHANNELS = [
    "Supraorbital_L",
    "Supraorbital_R",
    "Zygomatic_L",
    "Zygomatic_R",
    "Temporal_EEG",
    "Glabella",
    "Temporal_R",
    "Nasolabial",
]
N_CH = len(CHANNELS)


@dataclass
class Quantiles:
    q1: np.ndarray
    median: np.ndarray
    q3: np.ndarray

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "q1": [float(x) for x in self.q1],
            "median": [float(x) for x in self.median],
            "q3": [float(x) for x in self.q3],
        }


@dataclass
class AutoIterLog:
    iteration: int
    offsets_uv2: list[float]
    delta_uv2: list[float]
    n_neutral: int
    entered: int
    left: int


@dataclass
class AutoResult:
    offsets_uv2: np.ndarray
    labels: list[str]
    rms: np.ndarray
    iterations: int
    log: list[AutoIterLog] = field(default_factory=list)
    q1q3_before: dict[str, Any] = field(default_factory=dict)
    q1q3_after: dict[str, Any] = field(default_factory=dict)
    algorithm_version: str = ALGORITHM_VERSION
    ok: bool = True
    error: str | None = None

    def summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "error": self.error,
            "algorithm_version": self.algorithm_version,
            "eq_mode": "automated",
            "eq_iterations": self.iterations,
            "eq_offsets_uv2": {
                ch: float(o) for ch, o in zip(CHANNELS, self.offsets_uv2)
            },
            "eq_auto_log": [asdict(row) for row in self.log],
            "eq_q1q3_before": self.q1q3_before,
            "eq_q1q3_after": self.q1q3_after,
            "n_windows": len(self.labels),
            "n_neutral_final": self.labels.count("NEUTRAL") if self.labels else 0,
        }


def load_reference(path: str | Path) -> dict[str, Any]:
    """Load eq_reference_neutral.json; ensure channel_power_median exists."""
    ref = json.loads(Path(path).read_text(encoding="utf-8"))
    if "channel_power_median" not in ref:
        rms_med = np.asarray(ref["channel_rms_median"], dtype=np.float64)
        ref["channel_power_median"] = (rms_med ** 2).tolist()
    return ref


def reference_power(ref: dict[str, Any]) -> np.ndarray:
    """Per-channel reference Neutral power (µV²)."""
    if "channel_power_median" in ref:
        return np.asarray(ref["channel_power_median"], dtype=np.float64)
    return np.asarray(ref["channel_rms_median"], dtype=np.float64) ** 2


def apply_eq(
    windows_base: list[np.ndarray],
    gains_db: np.ndarray | None,
    offsets_uv2: np.ndarray,
) -> list[np.ndarray]:
    """Power-domain EQ: target_P = max(P * 10^(g/10) + o, eps); scale samples."""
    if gains_db is None:
        gains_db = np.zeros(N_CH, dtype=np.float64)
    gains_db = np.asarray(gains_db, dtype=np.float64)
    offsets_uv2 = np.asarray(offsets_uv2, dtype=np.float64)
    gain_pow = 10.0 ** (gains_db / 10.0)
    out = []
    for w in windows_base:
        arr = np.asarray(w, dtype=np.float64)
        rms = np.sqrt(np.mean(arr ** 2, axis=1))
        p = rms ** 2
        target_p = np.maximum(p * gain_pow + offsets_uv2, EPS_P)
        target_rms = np.sqrt(target_p)
        scale = target_rms / np.maximum(rms, EPS_AMP)
        out.append(arr * scale[:, np.newaxis])
    return out


def apply_eq_window(samples: np.ndarray, offsets_uv2: np.ndarray) -> np.ndarray:
    """Apply power offsets to one [C, T] window; return float32."""
    return apply_eq([samples], None, offsets_uv2)[0].astype(np.float32)


def _neutral_indices(labels: list[str]) -> list[int]:
    return [i for i, lab in enumerate(labels) if lab == "NEUTRAL"]


def neutral_power_quantiles(labels: list[str], rms: np.ndarray) -> Quantiles | None:
    idx = _neutral_indices(labels)
    if not idx:
        return None
    sub = np.asarray(rms[idx], dtype=np.float64) ** 2
    return Quantiles(
        q1=np.percentile(sub, 25, axis=0),
        median=np.median(sub, axis=0),
        q3=np.percentile(sub, 75, axis=0),
    )


def auto_calibrate(
    model,
    windows: list[np.ndarray],
    ref_power: np.ndarray,
    max_iters: int = 5,
    score_fn: ScoreFn | None = None,
    offset_mode: str = "any",
) -> AutoResult:
    """Iterative Neutral power-offset calibration (gains fixed at 0)."""
    if offset_mode not in ("any", "remove_only"):
        raise ValueError(f"unknown offset_mode: {offset_mode}")
    if not windows:
        return AutoResult(
            offsets_uv2=np.zeros(N_CH),
            labels=[],
            rms=np.zeros((0, N_CH)),
            iterations=0,
            ok=False,
            error="no windows",
        )

    def _run(wins: list[np.ndarray]) -> tuple[list[str], np.ndarray]:
        if score_fn is not None:
            return score_fn(wins)
        if model is None:
            raise ValueError("auto_calibrate requires model or score_fn")
        labels, rms_rows = [], []
        for w in wins:
            result = model.predict(w)
            labels.append(str(result.label).upper())
            rms_rows.append(np.sqrt(np.mean(np.asarray(w, dtype=np.float64) ** 2, axis=1)))
        return labels, np.vstack(rms_rows)

    ref_power = np.asarray(ref_power, dtype=np.float64)
    zeros_g = np.zeros(N_CH, dtype=np.float64)
    offsets = np.zeros(N_CH, dtype=np.float64)

    labels0, rms_raw = _run(windows)
    q_before = neutral_power_quantiles(labels0, rms_raw)
    if q_before is None:
        return AutoResult(
            offsets_uv2=offsets,
            labels=labels0,
            rms=rms_raw,
            iterations=0,
            ok=False,
            error="no NEUTRAL windows in baseline",
            q1q3_before={
                "user": None,
                "ref_power_median": [float(x) for x in ref_power],
            },
        )

    q1q3_before = {
        "user": q_before.to_dict(),
        "ref_power_median": [float(x) for x in ref_power],
    }

    log: list[AutoIterLog] = []
    prev_neu: set[int] = set()
    labels, rms = labels0, rms_raw

    for it in range(1, max_iters + 1):
        neu = _neutral_indices(labels)
        if not neu:
            return AutoResult(
                offsets_uv2=offsets,
                labels=labels,
                rms=rms,
                iterations=it - 1,
                log=log,
                q1q3_before=q1q3_before,
                ok=False,
                error=f"no NEUTRAL windows at iteration {it}",
            )

        p_user = np.median(rms_raw[neu] ** 2, axis=0)
        new_offsets = ref_power - p_user
        if offset_mode == "remove_only":
            new_offsets = np.maximum(new_offsets, 0.0)
        delta = new_offsets - offsets
        neu_set = set(neu)
        entered = len(neu_set - prev_neu) if prev_neu else len(neu_set)
        left = len(prev_neu - neu_set) if prev_neu else 0

        log.append(
            AutoIterLog(
                iteration=it,
                offsets_uv2=[float(x) for x in new_offsets],
                delta_uv2=[float(x) for x in delta],
                n_neutral=len(neu),
                entered=entered,
                left=left,
            )
        )
        offsets = new_offsets
        prev_neu = neu_set

        wins_eq = apply_eq(windows, zeros_g, offsets)
        labels, rms = _run(wins_eq)

    q_after = neutral_power_quantiles(labels, rms)
    q1q3_after = {
        "user": q_after.to_dict() if q_after else None,
        "ref_power_median": [float(x) for x in ref_power],
    }

    return AutoResult(
        offsets_uv2=offsets,
        labels=labels,
        rms=rms,
        iterations=max_iters,
        log=log,
        q1q3_before=q1q3_before,
        q1q3_after=q1q3_after,
        ok=True,
    )
