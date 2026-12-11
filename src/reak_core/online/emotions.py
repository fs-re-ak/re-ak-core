# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RE-AK Technologies Inc.
"""
Online (causal) emotion classification of one headset stream.

Online counterpart of :func:`reak_core.femg.emotions.compute_emotions`, for live use. Differences from
the offline computation, all forced by causality:

- Filters: the release's notch and bandpass run forward only (``sosfilt`` with state) instead of
  zero-phase over the whole recording. RMS, WL and MDF depend on magnitude, so the change is small.
- Calibration: releases with ``amplitude_calibration`` ``"none"`` (2.7.0, 2.11.0–2.15.0) do not
  use subject stats. The first valid window after the filter warm-up is scored; nothing is buffered
  and ``set_amplitude_stats`` is not called. ``"neutral_power_auto"`` (2.16.1 / 2.16.3) buffers the
  first ``min_calibration_windows`` valid windows and calls ``set_subject_context`` once for the
  initial offsets; afterwards each window is scored twice — without offsets to decide whether its
  raw channel power joins the Neutral ring (same no-EQ Neutral set as offline Auto; ``ANGER-LOW``
  counts as Neutral for membership), and with the current offsets for the live label. High-RMS
  windows skip the ring update. Offsets stay on this classifier and are installed on the shared
  model around each predict so several headsets can share one load. Other releases keep a ring
  buffer of the last ``calibration_windows`` valid
  windows (default 600 = 5 min at 2 Hz), recomputed at every window with the release's own math
  (gated p95 + cold-start prior for 2.6.0, mean / std otherwise). 2.9.0 / 2.10.0 do not use that
  buffer: each classifier keeps the release's causal neutral (``advance_to`` the window start,
  predict, then ``push`` the finished window). No label is emitted until
  ``min_calibration_windows`` windows (default 60 = 30 s) have been seen, except for ``"none"``;
  session-neutral and Neutral-power-Auto releases still collect those windows before scoring.
- High-RMS artifact rule (gated / one-hot releases): a window whose summed RMS exceeds the threshold
  takes the label of the latest clean window within ``max_gap`` windows **before** it (never after),
  otherwise Neutral.
- Intensity product (2.19.0+): labels are ungated (RMS enable floors cleared around predict); artefact
  is mean channel-RMS ≥ 100 µV or mean EMG MDF < 35.5 Hz; fill borrows the latest clean label within
  3.05 s **before** (never future), else Neutral; ``Emotions.csv`` cells are CDF intensity rows.

Windows are 2.0 s every 0.5 s on the offline grid, so results are on the 2 Hz timebase. Several streams
may share one loaded model: each classifier injects its own calibration before predicting.

Author(s):
    RE-AK Technologies Inc., Fall 2026
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import butter, iirnotch, tf2sos

from reak_core.constants import EXG_SAMPLING_RATE, N_CHANNELS
from reak_core.femg.emotions import _confidence, _intensities
from reak_core.femg.intensity import (
    ARTEFACT_MAX_GAP_S,
    IntensityCdf,
    intensity_for_label,
    intensity_row,
    is_artefact,
    public_label,
    release_has_intensity,
    window_mdf_mean,
    window_rms_mean,
)
from reak_core.femg.signal import FILTER_ORDER, NOTCH_Q, STEP_SAMPLES, WINDOW_SAMPLES
from reak_core.io.exg import invalid_mask
from reak_core.models import EMOTION_COLUMNS, EmotionModel, load_model
from reak_core.online.stream import CausalSosFilter, SampleClock, Windower

FILTER_WARMUP_SAMPLES = EXG_SAMPLING_RATE
"""Samples skipped after a (re)start before the first window, while the filters settle (1 s)."""

_CURRENT_OFFSETS = object()
"""Sentinel: use this headset's stored Neutral-power offsets in ``_predict_with_power_offsets``."""


@dataclass
class OnlineEmotionResult:
    """One window on the 2 Hz timebase."""

    sample: int
    """Sample index of the window centre, from session start."""
    time_s: float
    """``sample / fs``: seconds since session start."""
    status: str
    """``"ok"``, ``"calibrating"`` (not enough windows yet) or ``"null"`` (invalid samples in the window)."""
    label: str | None = None
    confidence: float | None = None
    intensities: dict[str, float] = field(default_factory=dict)
    """Values written to ``Emotions.csv`` (one-hot of the label, or probabilities), empty unless ``ok``."""
    probabilities: dict[str, float] = field(default_factory=dict)
    channel_rms: np.ndarray | None = None
    high_rms_artifact: bool = False
    relabel_reason: str | None = None
    """``"high_rms_borrowed"``, ``"high_rms_neutral"`` or ``"low_confidence"`` when the label was changed."""


def _filter_sos(model: EmotionModel, fs: float) -> np.ndarray:
    nyq = fs / 2.0
    spec = model.preprocess
    sections = []
    if spec.notch_hz is not None and spec.notch_hz > 0:
        b, a = iirnotch(spec.notch_hz / nyq, NOTCH_Q)
        sections.append(tf2sos(b, a))
    sections.append(
        butter(FILTER_ORDER, [spec.bandpass_low / nyq, spec.bandpass_high / nyq], btype="bandpass", output="sos")
    )
    single = np.vstack(sections)
    # Zero-phase filtering applies the filter twice (|H|²). Running the cascade twice forward gives the same
    # magnitude response, which is what RMS, WL and MDF depend on; only the phase differs.
    return np.vstack([single, single])


class OnlineEmotionClassifier:
    """Stateful causal emotion classifier for one headset."""

    def __init__(
        self,
        model: str | EmotionModel | None = None,
        *,
        fs: float = EXG_SAMPLING_RATE,
        calibration_windows: int = 600,
        min_calibration_windows: int = 60,
        max_fill_samples: int = 500,
        window_samples: int | None = None,
        step_samples: int | None = None,
    ) -> None:
        if not isinstance(model, EmotionModel):
            model = load_model(model)
        if not hasattr(model, "set_amplitude_stats"):
            raise TypeError(f"model {model.info.key} does not support online calibration")
        if not 0 < min_calibration_windows <= calibration_windows:
            raise ValueError("expected 0 < min_calibration_windows <= calibration_windows")
        self.model = model
        self.fs = fs
        self.post = model.postprocess
        self.calibration_windows = calibration_windows
        self.min_calibration_windows = min_calibration_windows
        self.window_samples = int(
            window_samples
            if window_samples is not None
            else getattr(model, "window_samples", None) or model.info.extra.get("window_samples") or WINDOW_SAMPLES
        )
        self.step_samples = int(
            step_samples
            if step_samples is not None
            else getattr(model, "step_samples", None) or model.info.extra.get("step_samples") or STEP_SAMPLES
        )
        self._sos = _filter_sos(model, fs)
        self._emg = list(model.emg_indices)
        self._clock = SampleClock(max_fill_samples)
        self._filter = CausalSosFilter(self._sos, N_CHANNELS)
        self._windower = Windower(self.window_samples, self.step_samples, warmup=FILTER_WARMUP_SAMPLES)
        self._session_neutral = self.model.amplitude_calibration == "session_neutral_p20"
        self._neutral_power_auto = self.model.amplitude_calibration == "neutral_power_auto"
        self._calibration_free = self.model.amplitude_calibration == "none"
        release_dir = model.info.release_dir
        if release_dir is None and hasattr(model, "release"):
            release_dir = model.release.path
        self._intensity_product = bool(getattr(model.postprocess, "intensity_product", False)) or release_has_intensity(
            release_dir
        )
        self._intensity_cdf: IntensityCdf | None = None
        if self._intensity_product:
            if release_dir is None:
                raise FileNotFoundError(f"{model.info.key}: intensity product requires a release directory")
            self._intensity_cdf = IntensityCdf.load(Path(release_dir) / "intensity_rms_cdf.npz")
        self.reset()

    # -- Lifecycle ----------------------------------------------------------------------------------

    def reset(self) -> None:
        """Forget everything: calibration, filters and windows (new session or new wearer)."""
        self._rms: deque[np.ndarray] = deque(maxlen=self.calibration_windows)
        self._wl: deque[np.ndarray] = deque(maxlen=self.calibration_windows)
        self._stats: tuple[np.ndarray, ...] | None = None
        self._last_clean: tuple[int, OnlineEmotionResult] | None = None
        self._last_clean_intensity: tuple[float, str] | None = None
        self._window_index = 0
        self._clock.reset()
        self._filter.reset()
        self._windower.reset()
        self._neutral_state: dict | None = None
        self._npa_windows: list[np.ndarray] = []
        self._npa_neutral_powers: deque[np.ndarray] = deque(maxlen=self.calibration_windows)
        self._npa_ref_power: np.ndarray | None = None
        self._npa_offset_mode: str = "any"
        self._power_offsets_uv2: np.ndarray | None = None

    @property
    def n_calibration_windows(self) -> int:
        if self._neutral_power_auto:
            if self._power_offsets_uv2 is None:
                return len(self._npa_windows)
            return len(self._npa_neutral_powers)
        return len(self._rms)

    @property
    def calibrated(self) -> bool:
        if self._calibration_free:
            return True
        if self._neutral_power_auto:
            return self._power_offsets_uv2 is not None
        return len(self._rms) >= self.min_calibration_windows

    # -- Processing ---------------------------------------------------------------------------------

    def push(self, samples: np.ndarray, first_sample: int | None = None) -> list[OnlineEmotionResult]:
        """Add raw µV samples ``(n, 8)`` starting at sample ``first_sample`` of the session.

        ``first_sample`` lets the classifier place blocks after lost packets: a gap of up to
        ``max_fill_samples`` becomes invalid samples (null windows), a longer one restarts the filters and
        windows (calibration is kept). Without it, blocks are assumed contiguous. Returns the windows
        completed by this block.
        """
        block = self._clock.feed(samples, first_sample)
        if block is None:
            return []
        if block.data.shape[1] != N_CHANNELS:
            raise ValueError(f"expected {N_CHANNELS} channels, got {block.data.shape[1]}")
        if block.restart:
            self._filter.reset()
            self._last_clean = None
            self._last_clean_intensity = None
        invalid = invalid_mask(block.data)
        filtered = self._filter.process(np.where(invalid, np.nan, block.data))
        any_invalid = invalid.any(axis=1)
        return [
            self._classify(start, chunk, bad)
            for start, chunk, bad in self._windower.feed(block.start, filtered, any_invalid, block.restart)
        ]

    def _predict_live(self, window: np.ndarray):
        """Score one filtered window; intensity product uses ungated labels."""
        if self._intensity_product:
            predict_ungated = getattr(self.model, "predict_ungated", None)
            if callable(predict_ungated):
                return predict_ungated(window)
        return self.model.predict(window)

    def _classify(self, start: int, chunk: np.ndarray, bad: np.ndarray) -> OnlineEmotionResult:
        self._window_index += 1
        centre = start + self.window_samples // 2
        base = {"sample": centre, "time_s": centre / self.fs}
        if bad.any() or not np.all(np.isfinite(chunk)):
            return OnlineEmotionResult(status="null", **base)
        window = chunk.T.astype(np.float64, copy=True)  # (8, window_samples), offline layout
        rms = np.sqrt(np.mean(window**2, axis=1))
        wl = np.sum(np.abs(np.diff(window[self._emg], axis=1)), axis=1)
        if self._calibration_free:
            result = self._predict_live(window)
        elif self._neutral_power_auto:
            # High-RMS windows still get a live label after warm-up, but must not enter the Neutral ring.
            artifact_preview = bool(rms.sum() > self.post.high_rms_threshold_uv)
            result = self._predict_neutral_power_auto(window, update_calibration=not artifact_preview)
            if result is None:
                return OnlineEmotionResult(status="calibrating", channel_rms=rms, **base)
        else:
            self._rms.append(rms)
            self._wl.append(wl)
            if self._session_neutral:
                result = self._predict_session_neutral(window, start)
                if result is None:
                    return OnlineEmotionResult(status="calibrating", channel_rms=rms, **base)
            else:
                if not self.calibrated:
                    return OnlineEmotionResult(status="calibrating", channel_rms=rms, **base)
                self._update_stats()
                self.model.set_amplitude_stats(*self._stats)
                result = self._predict_live(window)
        if self._intensity_product and self._intensity_cdf is not None:
            return self._finish_intensity(result, rms, base)
        label = result.label
        confidence = _confidence(result, self.post.one_hot)
        intensities = dict(zip(EMOTION_COLUMNS, _intensities(result, self.post.one_hot)))
        artifact = bool(rms.sum() > self.post.high_rms_threshold_uv)
        out = OnlineEmotionResult(
            status="ok",
            label=label,
            confidence=confidence,
            intensities=intensities,
            probabilities=dict(result.probabilities),
            channel_rms=rms,
            high_rms_artifact=artifact,
            **base,
        )
        if artifact and self.post.high_rms_enabled:
            self._apply_high_rms(out)
        elif self.post.low_confidence_enabled and confidence < self.post.low_confidence_threshold:
            out.relabel_reason = "low_confidence"
            out.intensities = {c: 0.0 for c in EMOTION_COLUMNS}
            if label in EMOTION_COLUMNS:
                out.intensities[label] = confidence
            out.intensities["Neutral"] = 1.0 - confidence
            out.label, out.confidence = "Neutral", 1.0 - confidence
        if not artifact:
            self._last_clean = (self._window_index, out)
        return out

    def _finish_intensity(self, result, rms: np.ndarray, base: dict) -> OnlineEmotionResult:
        """Build a live intensity row: ungated label → causal artefact fill → CDF intensity."""
        ungated = public_label(result)
        rms_mean = window_rms_mean(result, self.model.feature_columns)
        mdf_mean = window_mdf_mean(result, self.model.feature_columns)
        artifact = is_artefact(rms_mean, mdf_mean)
        filled = ungated
        reason = None
        if artifact:
            t = float(base["time_s"])
            donor = self._last_clean_intensity
            if donor is not None and (t - donor[0]) <= ARTEFACT_MAX_GAP_S:
                filled = donor[1]
                reason = "intensity_artefact_borrowed"
            else:
                filled = "Neutral"
                reason = "intensity_artefact_neutral"
        intensity = intensity_for_label(self._intensity_cdf, filled, rms_mean)
        intensities = dict(zip(EMOTION_COLUMNS, intensity_row(filled, intensity)))
        out = OnlineEmotionResult(
            status="ok",
            label=filled,
            confidence=float(intensity if filled != "Neutral" else 1.0),
            intensities=intensities,
            probabilities=dict(result.probabilities),
            channel_rms=rms,
            high_rms_artifact=artifact,
            relabel_reason=reason,
            **base,
        )
        if not artifact:
            self._last_clean_intensity = (float(base["time_s"]), ungated)
        return out

    def _apply_high_rms(self, out: OnlineEmotionResult) -> None:
        """Past-only high-RMS rule: borrow the latest clean window within ``max_gap`` windows, else Neutral."""
        if (
            self._last_clean is not None
            and self._window_index - self._last_clean[0] <= self.post.high_rms_max_gap_windows
        ):
            donor = self._last_clean[1]
            out.label, out.confidence = donor.label, donor.confidence
            out.intensities = dict(donor.intensities)
            out.relabel_reason = "high_rms_borrowed"
        else:
            out.label, out.confidence = "Neutral", 1.0
            out.intensities = {c: (1.0 if c == "Neutral" else 0.0) for c in EMOTION_COLUMNS}
            out.relabel_reason = "high_rms_neutral"

    def _predict_neutral_power_auto(self, window: np.ndarray, *, update_calibration: bool = True):
        """Initial Auto on the warm-up buffer, then dual-path continuous Neutral power updates.

        Offline 2.16.1 fits once on the whole recording. Online: buffer
        ``min_calibration_windows`` valid windows and call ``set_subject_context`` once; seed a
        Neutral-power ring from no-EQ Neutrals in that buffer; afterwards score without offsets to
        decide ring membership (avoids Neutral chasing) and with offsets for the live label.
        Offsets stay on this classifier and are installed on the shared model around each predict.
        Returns ``None`` while still buffering.
        """
        if self._power_offsets_uv2 is None:
            self._npa_windows.append(np.asarray(window, dtype=np.float64, copy=True))
            if len(self._npa_windows) < self.min_calibration_windows:
                return None
            self._fit_initial_neutral_power_auto()
        elif update_calibration:
            raw = self._predict_with_power_offsets(window, offsets=None)
            if self._npa_counts_as_neutral(raw):
                power = np.mean(np.asarray(window, dtype=np.float64) ** 2, axis=1)
                self._npa_neutral_powers.append(power)
                self._refresh_power_offsets_from_neutral_powers()
        return self._predict_with_power_offsets(window)

    @staticmethod
    def _npa_counts_as_neutral(result) -> bool:  # noqa: ANN001
        """Offline Auto treats ANGER-LOW as Neutral for membership; mirror that online."""
        emitted = (getattr(result, "emitted_label", None) or result.label or "").upper()
        return emitted in ("NEUTRAL", "ANGER-LOW")

    def _fit_initial_neutral_power_auto(self) -> None:
        """Run recording Auto on the warm-up windows and seed the continuous Neutral-power ring."""
        self._npa_ensure_config()
        inner = self.model._predictor._model
        previous = getattr(inner, "_power_offsets_uv2", None)
        try:
            self.model.set_subject_context(np.stack(self._npa_windows))
            offsets = getattr(inner, "_power_offsets_uv2", None)
            if offsets is None:
                raise RuntimeError(f"{self.model.info.key}: neutral_power_auto did not store offsets")
            self._power_offsets_uv2 = np.asarray(offsets, dtype=np.float64).copy()
        finally:
            inner._power_offsets_uv2 = previous
        for warm in self._npa_windows:
            raw = self._predict_with_power_offsets(warm, offsets=None)
            if self._npa_counts_as_neutral(raw):
                self._npa_neutral_powers.append(np.mean(np.asarray(warm, dtype=np.float64) ** 2, axis=1))
        self._npa_windows.clear()

    def _npa_ensure_config(self) -> None:
        if self._npa_ref_power is not None:
            return
        inner = self.model._predictor._model
        ref = getattr(inner, "_eq_ref_power", None)
        if ref is None:
            raise RuntimeError(
                f"{self.model.info.key}: neutral_power_auto requires eq_reference_neutral.json"
            )
        self._npa_ref_power = np.asarray(ref, dtype=np.float64).copy()
        cfg = self.model.release.config().get("neutral_power_auto") or {}
        self._npa_offset_mode = str(cfg.get("offset_mode", "any"))

    def _refresh_power_offsets_from_neutral_powers(self) -> None:
        """``o = P_ref − median(P_neutral)``, matching offline Auto with ``max_iters=1``."""
        if not self._npa_neutral_powers or self._npa_ref_power is None:
            return
        p_user = np.median(np.stack(self._npa_neutral_powers), axis=0)
        new_offsets = self._npa_ref_power - p_user
        if self._npa_offset_mode == "remove_only":
            new_offsets = np.maximum(new_offsets, 0.0)
        self._power_offsets_uv2 = np.asarray(new_offsets, dtype=np.float64)

    def _predict_with_power_offsets(self, window: np.ndarray, offsets: np.ndarray | None | object = _CURRENT_OFFSETS):
        """Score ``window`` with the given offsets (default: this headset's current offsets)."""
        if offsets is _CURRENT_OFFSETS:
            offsets = self._power_offsets_uv2
        inner = self.model._predictor._model
        previous = getattr(inner, "_power_offsets_uv2", None)
        try:
            inner._power_offsets_uv2 = None if offsets is None else np.asarray(offsets, dtype=np.float64)
            return self._predict_live(window)
        finally:
            inner._power_offsets_uv2 = previous

    def _predict_session_neutral(self, window: np.ndarray, start: int):
        """Score one window with this headset's causal neutral, then store the finished window.

        The loaded model is shared across headsets, so this classifier installs its own neutral
        before the call and copies it back afterwards. ``advance_to`` runs before ``push``, so the
        window being scored is not part of its own update. Returns ``None`` while still calibrating;
        the window is pushed either way.
        """
        inner = self.model._predictor._model
        self._install_neutral(inner)
        try:
            t_start = start / self.fs
            t_end = (start + window.shape[1]) / self.fs
            inner.advance_to(t_start)
            result = self._predict_live(window) if self.calibrated else None
            inner.push(window, t_end)
            return result
        finally:
            self._neutral_state = self._capture_neutral(inner)

    def _install_neutral(self, inner) -> None:  # noqa: ANN001
        state = self._neutral_state
        if state is None:
            inner.reset_causal()
            return
        inner.n_rms = np.asarray(state["n_rms"], dtype=np.float64)
        inner.n_wl = np.asarray(state["n_wl"], dtype=np.float64)
        inner._hist_rms = [np.asarray(row, dtype=np.float64) for row in state["hist_rms"]]
        inner._hist_wl = [np.asarray(row, dtype=np.float64) for row in state["hist_wl"]]
        inner._hist_end = [float(t) for t in state["hist_end"]]
        inner._bucket = int(state["bucket"])

    @staticmethod
    def _capture_neutral(inner) -> dict:  # noqa: ANN001
        return {
            "n_rms": np.asarray(inner.n_rms, dtype=np.float64).tolist(),
            "n_wl": np.asarray(inner.n_wl, dtype=np.float64).tolist(),
            "hist_rms": [np.asarray(row, dtype=np.float64).tolist() for row in inner._hist_rms],
            "hist_wl": [np.asarray(row, dtype=np.float64).tolist() for row in inner._hist_wl],
            "hist_end": [float(t) for t in inner._hist_end],
            "bucket": int(inner._bucket),
        }

    def _update_stats(self) -> None:
        rms = np.stack(self._rms)
        wl = np.stack(self._wl)
        if self.model.amplitude_calibration == "gated_prior":
            self._stats = tuple(self.model.gated_prior_stats(rms, wl))
        else:
            self._stats = (rms.mean(axis=0), rms.std(axis=0), wl.mean(axis=0), wl.std(axis=0))

    # -- Checkpointing ------------------------------------------------------------------------------

    def state_dict(self) -> dict:
        """Calibration history, JSON-serialisable. Filters and windows restart after a reload."""
        state = {
            "model": self.model.info.key,
            "rms": np.stack(self._rms).tolist() if self._rms else [],
            "wl": np.stack(self._wl).tolist() if self._wl else [],
        }
        if self._neutral_state is not None:
            state["session_neutral"] = self._neutral_state
        if self._power_offsets_uv2 is not None:
            state["power_offsets_uv2"] = self._power_offsets_uv2.tolist()
            state["npa_neutral_powers"] = [p.tolist() for p in self._npa_neutral_powers]
            state["npa_offset_mode"] = self._npa_offset_mode
            if self._npa_ref_power is not None:
                state["npa_ref_power"] = self._npa_ref_power.tolist()
        elif self._npa_windows:
            state["npa_windows"] = [w.tolist() for w in self._npa_windows]
        return state

    def load_state_dict(self, state: dict) -> None:
        if state.get("model") != self.model.info.key:
            raise ValueError(f"checkpoint is for model {state.get('model')}, not {self.model.info.key}")
        self.reset()
        self._rms.extend(np.asarray(r, dtype=np.float64) for r in state.get("rms", []))
        self._wl.extend(np.asarray(w, dtype=np.float64) for w in state.get("wl", []))
        neutral = state.get("session_neutral")
        self._neutral_state = neutral if isinstance(neutral, dict) else None
        offsets = state.get("power_offsets_uv2")
        if offsets is not None:
            self._power_offsets_uv2 = np.asarray(offsets, dtype=np.float64)
            self._npa_neutral_powers.extend(
                np.asarray(p, dtype=np.float64) for p in state.get("npa_neutral_powers", [])
            )
            if "npa_ref_power" in state:
                self._npa_ref_power = np.asarray(state["npa_ref_power"], dtype=np.float64)
            else:
                self._npa_ensure_config()
            self._npa_offset_mode = str(state.get("npa_offset_mode", self._npa_offset_mode))
        else:
            self._npa_windows = [np.asarray(w, dtype=np.float64) for w in state.get("npa_windows", [])]
