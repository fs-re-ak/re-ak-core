# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RE-AK Technologies Inc.
"""
Intensity product for classical-emotion releases that ship ``intensity_rms_cdf.npz``.

Canonical ``Emotions.csv`` rows use ungated labels (Neutral Auto + classifier only; no RMS
enable gate), optional artefact fill, then CDF intensity: for emotion ``E`` with intensity
``I``, write ``E=I``, ``Neutral=1−I``, others ``0``; Neutral labels stay ``Neutral=1``.

Author(s):
    RE-AK Technologies Inc., Fall 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reak_core.models.base import EMOTION_COLUMNS, EmotionWindowResult

ARTEFACT_RMS_UV = 100.0
"""Mean channel-RMS (µV) at or above which a window is marked artefact."""

ARTEFACT_MDF_HZ = 35.5
"""Mean EMG MDF (Hz) below which a window is marked artefact."""

ARTEFACT_MAX_GAP_S = 3.05
"""Borrow nearest clean label within this many seconds, else Neutral."""

_LABEL_TO_CDF = {col: col.upper() for col in EMOTION_COLUMNS}
_CDF_TO_LABEL = {v: k for k, v in _LABEL_TO_CDF.items()}


@dataclass(frozen=True)
class IntensityCdf:
    """Sorted train-pool ``rms_mean`` arrays keyed by public emotion label."""

    arrays: dict[str, np.ndarray]

    @classmethod
    def load(cls, path: Path | str) -> IntensityCdf:
        data = np.load(Path(path))
        arrays: dict[str, np.ndarray] = {}
        for key in data.files:
            if not key.startswith("rms_"):
                continue
            cdf_name = key[4:].upper()
            label = _CDF_TO_LABEL.get(cdf_name)
            if label is None:
                continue
            arrays[label] = np.asarray(data[key], dtype=np.float64)
        missing = [c for c in EMOTION_COLUMNS if c not in arrays]
        if missing:
            raise ValueError(f"intensity CDF missing classes: {missing}")
        return cls(arrays=arrays)

    def evaluate(self, label: str, rms_mean: float) -> float:
        """Empirical CDF ``F_label(rms_mean)`` clamped to ``[0, 1]``."""
        arr = self.arrays.get(label)
        if arr is None or arr.size == 0:
            return 0.0
        rank = int(np.searchsorted(arr, float(rms_mean), side="right"))
        return float(np.clip(rank / arr.size, 0.0, 1.0))


def release_has_intensity(release_dir: Path | str | None) -> bool:
    """True when the release ships the intensity CDF artefact."""
    if release_dir is None:
        return False
    return (Path(release_dir) / "intensity_rms_cdf.npz").is_file()


def window_rms_mean(result: EmotionWindowResult, feature_columns: list[str] | None = None) -> float:
    """Mean channel-RMS (µV); prefer the ``rms_mean`` feature when present."""
    cols = feature_columns or []
    if "rms_mean" in cols and result.model_features is not None and result.model_features.size == len(cols):
        return float(result.model_features[cols.index("rms_mean")])
    return float(np.mean(np.asarray(result.channel_rms, dtype=np.float64)))


def window_mdf_mean(result: EmotionWindowResult, feature_columns: list[str]) -> float:
    """Mean of EMG ``mdf_*`` features (Hz); ``nan`` when unavailable."""
    idxs = [i for i, name in enumerate(feature_columns) if name.startswith("mdf_")]
    if not idxs or result.model_features is None or result.model_features.size != len(feature_columns):
        return float("nan")
    return float(np.mean(np.asarray(result.model_features, dtype=np.float64)[idxs]))


def is_artefact(rms_mean: float, mdf_mean: float) -> bool:
    """Artefact when mean RMS ≥ 100 µV or mean EMG MDF < 35.5 Hz."""
    if np.isfinite(rms_mean) and rms_mean >= ARTEFACT_RMS_UV:
        return True
    if np.isfinite(mdf_mean) and mdf_mean < ARTEFACT_MDF_HZ:
        return True
    return False


def public_label(result: EmotionWindowResult) -> str:
    """Stack label for intensity (ANGER-LOW collapses to Anger via ``result.label``)."""
    label = result.label if result.label in EMOTION_COLUMNS else "Neutral"
    return label


def fill_labels(
    timestamps_s: np.ndarray,
    labels: list[str],
    artefact: np.ndarray,
    *,
    max_gap_s: float = ARTEFACT_MAX_GAP_S,
    causal: bool = False,
) -> list[str]:
    """Replace artefact labels with the nearest clean label within ``max_gap_s``.

    Offline uses bidirectional nearest-clean; online (``causal=True``) only looks backward.
    Outside the gap (or with no clean neighbour) the filled label is Neutral.
    """
    n = len(labels)
    times = np.asarray(timestamps_s, dtype=np.float64)
    art = np.asarray(artefact, dtype=bool)
    filled = list(labels)
    clean_idx = np.flatnonzero(~art)
    for i in range(n):
        if not art[i]:
            continue
        t = times[i]
        if causal:
            candidates = clean_idx[clean_idx < i]
        else:
            candidates = clean_idx
        if candidates.size == 0:
            filled[i] = "Neutral"
            continue
        gaps = np.abs(times[candidates] - t)
        best = int(candidates[int(np.argmin(gaps))])
        if abs(times[best] - t) <= max_gap_s:
            filled[i] = labels[best]
        else:
            filled[i] = "Neutral"
    return filled


def intensity_row(label: str, intensity: float) -> list[float]:
    """One Emotions.csv intensity row (sums to 1)."""
    if label == "Neutral" or label not in EMOTION_COLUMNS:
        return [1.0 if c == "Neutral" else 0.0 for c in EMOTION_COLUMNS]
    i = float(np.clip(intensity, 0.0, 1.0))
    return [i if c == label else (1.0 - i if c == "Neutral" else 0.0) for c in EMOTION_COLUMNS]


def intensity_for_label(cdf: IntensityCdf, label: str, rms_mean: float) -> float:
    """Product intensity ``I`` for a filled label (Neutral → 1.0)."""
    if label == "Neutral" or label not in EMOTION_COLUMNS:
        return 1.0
    return cdf.evaluate(label, rms_mean)


def neutral_intensity_inverted(cdf: IntensityCdf, rms_mean: float) -> float:
    """Reference sidecar: ``1 − F_Neutral(rms)``."""
    return float(np.clip(1.0 - cdf.evaluate("Neutral", rms_mean), 0.0, 1.0))
