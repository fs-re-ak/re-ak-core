"""ClassicalEmotionModel — runtime wrapper for the sklearn-based artifact.

This module is the only thing the runtime layer needs to import.  It has no
dependency on training code, pandas, or YAML.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import json
import numpy as np

from exg_emotion.core.interfaces import EmotionModel
from exg_emotion.core.types import EmotionPrediction
from exg_emotion.core.validation import validate_input
from exg_emotion.models.classical_v1.features import (
    FEATURE_SETS,
    _TEMPORAL_EEG_NAME,
    _DEFAULT_EMG_INDICES,
    _DEFAULT_ZYG_L,
    _DEFAULT_ZYG_R,
    _DEFAULT_ANT_A,
    _DEFAULT_ANT_B,
    _DEFAULT_ANT_C,
    _DEFAULT_ANT_D,
    _DEFAULT_NM_A_N,
    _DEFAULT_NM_A_M,
    _DEFAULT_NM_B_N,
    _DEFAULT_NM_B_M,
)

_EXTENDED_FAMILY = {"extended", "extended_nm_a", "extended_nm_a_brow", "extended_nm_a_lp", "extended_nm_b", "extended_nm_ab", "extended_nm_a_corr", "extended_nm_a_relrms", "extended_nm_a_floor"}
_AS_PAIR = frozenset({"ANGER", "SURPRISE"})

_CONTEMPT_VARIANTS = ("CONTEMPT_LEFT", "CONTEMPT_RIGHT")
_CONTEMPT_OUT = "CONTEMPT"


def _public_emotion_label(label: str) -> str:
    """Map internal labels to the 8-way public emotion name."""
    text = str(label)
    if text.upper() == "ANGER-LOW":
        return "ANGER"
    if text.startswith("CONTEMPT"):
        return _CONTEMPT_OUT
    return text


def merge_contempt_output(
    label: str,
    probabilities: dict,
) -> tuple[str, dict]:
    """Collapse CONTEMPT_LEFT / CONTEMPT_RIGHT into CONTEMPT after classification.

    Training stays 9-class. This only rewrites the returned label and
    sums the two laterality probabilities.
    """
    if not any(k in probabilities for k in _CONTEMPT_VARIANTS):
        return label, dict(probabilities)
    merged: dict = {}
    mass = 0.0
    for key, value in probabilities.items():
        if key in _CONTEMPT_VARIANTS:
            mass += float(value)
        else:
            merged[key] = float(value)
    merged[_CONTEMPT_OUT] = mass
    out_label = _CONTEMPT_OUT if label in _CONTEMPT_VARIANTS else label
    return out_label, merged


def public_labels(internal_labels: list, merge: bool) -> list:
    """Map internal classifier labels to the labels ``predict()`` returns."""
    if not merge:
        return list(internal_labels)
    out: list = []
    seen = False
    for lbl in internal_labels:
        if lbl in _CONTEMPT_VARIANTS:
            if not seen:
                out.append(_CONTEMPT_OUT)
                seen = True
        else:
            out.append(lbl)
    return out


class ClassicalEmotionModel(EmotionModel):
    """EmotionModel backed by a joblib-serialised sklearn Pipeline.

    Do not instantiate directly.  Use :meth:`from_release_dir` or
    :meth:`from_artifact` in production.

    Parameters
    ----------
    pipeline:
        A fitted sklearn ``Pipeline`` that accepts a flat 1-D feature vector
        and exposes ``predict_proba``.
    labels:
        Ordered list of class labels matching the pipeline's class indices.
    name:
        Model family name (e.g. ``"classical-emotion"``).
    version:
        Semantic version string.
    expected_channels:
        Number of input channels declared in the manifest.
    expected_samples:
        Number of samples per window declared in the manifest.
    channel_names:
        Optional ordered channel names for strict channel-name validation.
    sample_rate_hz:
        Nominal sample rate; used for feature extraction and validation only.
    """

    def __init__(
        self,
        pipeline,  # sklearn Pipeline — no static import so runtime stays slim
        labels: List[str],
        name: str,
        version: str,
        expected_channels: int = 8,
        expected_samples: int = 500,
        channel_names: Optional[List[str]] = None,
        sample_rate_hz: float = 250.0,
        feature_set: str = "full",
        channel_indices: Optional[List[int]] = None,
        merge_contempt: bool = False,
        amplitude_calibration: str = "mean_std",
        prior_rms: Optional[np.ndarray] = None,
        prior_wl: Optional[np.ndarray] = None,
        gate_k: float = 2.0,
        prior_n0: float = 10.0,
        suppress_fear: bool = False,
        specialist_pipeline=None,
        specialist_labels: Optional[List[str]] = None,
        floor_stats: Optional[dict] = None,
        rms_enable_thresholds: Optional[dict] = None,
        rms_enable_preset: Optional[str] = None,
        rms_under_gate_labels: Optional[dict] = None,
        neutral_power_auto: Optional[dict] = None,
        eq_ref_power: Optional[np.ndarray] = None,
    ) -> None:
        self._pipeline = pipeline
        self._labels = labels
        self._name = name
        self._version = version
        self._expected_channels = expected_channels
        self._expected_samples = expected_samples
        self._channel_names = channel_names
        self._sample_rate_hz = sample_rate_hz
        self._feature_set = feature_set
        # Optional channel sub-selection (0-based indices into the raw input)
        self._channel_indices = channel_indices
        self._merge_contempt = merge_contempt
        self._amplitude_calibration = amplitude_calibration
        self._prior_rms = None if prior_rms is None else np.asarray(prior_rms, dtype=np.float64)
        self._prior_wl = None if prior_wl is None else np.asarray(prior_wl, dtype=np.float64)
        self._gate_k = float(gate_k)
        self._prior_n0 = float(prior_n0)
        self._suppress_fear = bool(suppress_fear)
        self._floor_stats = floor_stats
        self._floor_baselines: Optional[np.ndarray] = None
        self._specialist_pipeline = specialist_pipeline
        self._specialist_labels = list(specialist_labels) if specialist_labels else []
        # Public-label → min mean channel-RMS required to emit that emotion.
        # NEUTRAL is always allowed. Empty / None disables the gate.
        # Preset (standard|sensitive) only remaps Anger enable (2.16.3+).
        from exg_emotion.models.classical_v1.rms_enable_gate import (
            resolve_enable_thresholds,
        )

        base_thr = {
            str(k): float(v)
            for k, v in dict(rms_enable_thresholds or {}).items()
        }
        self._rms_enable_preset = str(rms_enable_preset or "standard").lower()
        self._rms_enable_thresholds = (
            resolve_enable_thresholds(base_thr, self._rms_enable_preset)
            if base_thr
            else {}
        )
        # Immutable copy of package defaults for reset_rms_enable_thresholds().
        self._rms_enable_thresholds_default = dict(self._rms_enable_thresholds)
        ug = dict(rms_under_gate_labels) if rms_under_gate_labels is not None else {}
        # Empty dict means legacy Neutral rewrite; None → 2.16.3 ANGER-LOW default
        # only when caller opts in via config. Keep legacy default (all → NEUTRAL)
        # unless under-gate map is provided.
        self._rms_under_gate_labels = {
            str(k): str(v) for k, v in ug.items()
        }
        self._rms_under_gate_labels_default = dict(self._rms_under_gate_labels)
        # Recording-level Neutral power Auto (2.16.1+). Offsets applied in predict
        # after set_subject_context; disabled when config omits the block.
        self._neutral_power_auto = (
            dict(neutral_power_auto) if neutral_power_auto else None
        )
        self._eq_ref_power = (
            None if eq_ref_power is None else np.asarray(eq_ref_power, dtype=np.float64)
        )
        self._power_offsets_uv2: Optional[np.ndarray] = None
        self.last_calibration: Optional[dict] = None
        if feature_set not in FEATURE_SETS:
            raise ValueError(
                f"Unknown feature_set '{feature_set}'. "
                f"Choose from: {list(FEATURE_SETS)}"
            )
        self._extract_fn = FEATURE_SETS[feature_set]
        # Subject calibration stats for rms_zscore (set via set_subject_context)
        self._subject_mean: Optional[np.ndarray] = None
        self._subject_std: Optional[np.ndarray] = None
        # Additional calibration stats for extended feature set (WL path)
        self._subject_wl_mean: Optional[np.ndarray] = None
        self._subject_wl_std: Optional[np.ndarray] = None
        self._rest_reference_ok: bool = True

        # Derived spatial indices for the extended feature set family.
        # All indices are into the full (post channel_indices) array —
        # for extended family models, channel_indices is always None so these
        # reference the standard 8-channel montage directly.
        if feature_set in _EXTENDED_FAMILY and channel_names:
            ch = list(channel_names)
            self._emg_indices: List[int] = [
                i for i, name in enumerate(ch) if name != _TEMPORAL_EEG_NAME
            ]
            self._zyg_l_idx: int = ch.index("Zygomatic_L")   if "Zygomatic_L"    in ch else _DEFAULT_ZYG_L
            self._zyg_r_idx: int = ch.index("Zygomatic_R")   if "Zygomatic_R"    in ch else _DEFAULT_ZYG_R
            self._ant_a_idx: int = ch.index("Glabella")       if "Glabella"       in ch else _DEFAULT_ANT_A
            self._ant_b_idx: int = ch.index("Supraorbital_L") if "Supraorbital_L" in ch else _DEFAULT_ANT_B
            self._ant_c_idx: int = ch.index("Supraorbital_R") if "Supraorbital_R" in ch else _DEFAULT_ANT_C
            self._ant_d_idx: int = ch.index("Temporal_R")     if "Temporal_R"     in ch else _DEFAULT_ANT_D
            # NM ratio channel indices — always derive both pairs so
            # extended_nm_ab can append A then B.
            self._nm_a_n_idx: int = ch.index("Glabella") if "Glabella" in ch else _DEFAULT_NM_A_N
            self._nm_a_m_indices: List[int] = [
                ch.index("Nasolabial") if "Nasolabial" in ch else _DEFAULT_NM_A_M[0]
            ]
            self._nm_b_n_idx: int = ch.index("Nasolabial") if "Nasolabial" in ch else _DEFAULT_NM_B_N
            self._nm_b_m_indices: List[int] = [
                ch.index("Zygomatic_L") if "Zygomatic_L" in ch else _DEFAULT_NM_B_M[0],
                ch.index("Zygomatic_R") if "Zygomatic_R" in ch else _DEFAULT_NM_B_M[1],
            ]
            # Single-variant aliases used by extended_nm_a / extended_nm_b
            if feature_set == "extended_nm_b":
                self._nm_n_idx: int = self._nm_b_n_idx
                self._nm_m_indices: List[int] = self._nm_b_m_indices
            else:
                self._nm_n_idx = self._nm_a_n_idx
                self._nm_m_indices = self._nm_a_m_indices
        else:
            self._emg_indices  = _DEFAULT_EMG_INDICES
            self._zyg_l_idx    = _DEFAULT_ZYG_L
            self._zyg_r_idx    = _DEFAULT_ZYG_R
            self._ant_a_idx    = _DEFAULT_ANT_A
            self._ant_b_idx    = _DEFAULT_ANT_B
            self._ant_c_idx    = _DEFAULT_ANT_C
            self._ant_d_idx    = _DEFAULT_ANT_D
            self._nm_a_n_idx   = _DEFAULT_NM_A_N
            self._nm_a_m_indices = list(_DEFAULT_NM_A_M)
            self._nm_b_n_idx   = _DEFAULT_NM_B_N
            self._nm_b_m_indices = list(_DEFAULT_NM_B_M)
            self._nm_n_idx     = _DEFAULT_NM_A_N
            self._nm_m_indices = list(_DEFAULT_NM_A_M)

    # ------------------------------------------------------------------
    # EmotionModel contract
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return self._version

    # ------------------------------------------------------------------
    # Subject calibration (required for rms_zscore models)
    # ------------------------------------------------------------------

    def set_subject_context(self, windows: np.ndarray) -> None:
        """Calibrate per-channel normalisation stats from this subject's windows.

        Must be called before :meth:`predict` when ``feature_set`` is
        ``"rms_zscore"`` or ``"extended"``.

        When ``neutral_power_auto`` is configured (2.16.1+), runs recording-level
        Neutral power-offset Auto and stores offsets for subsequent
        :meth:`predict` calls. Do not call for gated-prior / floor recipes that
        already own this hook.

        Parameters
        ----------
        windows:
            Shape ``[n_windows, n_channels, n_samples]`` — all windows from
            the subject being classified.
        """
        from exg_emotion.models.classical_v1.features import compute_rms_batch, compute_wl_batch

        if self._neutral_power_auto:
            self._set_neutral_power_auto_context(windows)
            return

        if self._feature_set == "extended_nm_a_floor" or self._amplitude_calibration == "floor_baseline":
            self._set_floor_context(windows)
            return

        if self._feature_set == "extended_nm_a_lp":
            from exg_emotion.models.classical_v1.features import (
                compute_rms_batch,
                compute_wl_batch,
                overall_emg_power,
                fit_low_power_stats,
            )
            rms = compute_rms_batch(windows)
            wl = compute_wl_batch(windows[:, self._emg_indices, :])
            power = overall_emg_power(rms, self._emg_indices)
            self._subject_mean, self._subject_std, ok, n_ref = fit_low_power_stats(rms, power)
            self._subject_wl_mean, self._subject_wl_std, _, _ = fit_low_power_stats(wl, power)
            self._rest_reference_ok = ok
            if not ok:
                print(
                    f"[low-power] rest band may not be rest "
                    f"(p20/p50 high, n_ref={n_ref})"
                )
        elif self._feature_set in _EXTENDED_FAMILY:
            if self._amplitude_calibration == "gated_prior":
                self._set_gated_prior_context(windows)
            else:
                rms = compute_rms_batch(windows)
                self._subject_mean = rms.mean(axis=0)
                self._subject_std = rms.std(axis=0)
                wl = compute_wl_batch(windows[:, self._emg_indices, :])
                self._subject_wl_mean = wl.mean(axis=0)
                self._subject_wl_std = wl.std(axis=0)
                self.last_calibration = {
                    "recipe": "mean_std",
                    "n_windows": int(windows.shape[0]),
                }
        else:
            if self._channel_indices is not None:
                windows = windows[:, self._channel_indices, :]
            rms = compute_rms_batch(windows)     # [n_windows, n_active_channels]
            self._subject_mean = rms.mean(axis=0)
            self._subject_std  = rms.std(axis=0)

    def set_amplitude_stats(
        self,
        rms_loc: np.ndarray,
        rms_scale: np.ndarray,
        wl_loc: np.ndarray | None = None,
        wl_scale: np.ndarray | None = None,
    ) -> None:
        """Inject RMS/WL location-scale without using HOLD test windows.

        *rms_loc* / *rms_scale* must match the RMS block (8 channels for
        ``extended_*``). *wl_loc* / *wl_scale* must match the EMG WL block
        (7 channels). Scales are floored at ``1e-12``.
        """
        self._subject_mean = np.asarray(rms_loc, dtype=np.float64)
        self._subject_std = np.maximum(np.asarray(rms_scale, dtype=np.float64), 1e-12)
        if wl_loc is not None:
            self._subject_wl_mean = np.asarray(wl_loc, dtype=np.float64)
        if wl_scale is not None:
            self._subject_wl_std = np.maximum(
                np.asarray(wl_scale, dtype=np.float64), 1e-12
            )

    def _set_neutral_power_auto_context(self, windows: np.ndarray) -> None:
        """Fit per-recording Neutral power offsets; apply them in predict."""
        from exg_emotion.models.classical_v1.neutral_power_auto import (
            ALGORITHM_VERSION,
            auto_calibrate,
        )

        if self._eq_ref_power is None:
            raise RuntimeError(
                "neutral_power_auto requires eq_reference_neutral.json "
                "(channel power / RMS median) in the release directory."
            )
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(
                "neutral_power_auto set_subject_context expects "
                "[n_windows, n_channels, n_samples]"
            )
        wins = [arr[i] for i in range(arr.shape[0])]
        cfg = self._neutral_power_auto or {}
        max_iters = max(1, int(cfg.get("max_iters", 1)))
        offset_mode = str(cfg.get("offset_mode", "any"))

        # Score without stored offsets so Auto's apply_eq is the only EQ path.
        self._power_offsets_uv2 = None

        def score_fn(batch: list[np.ndarray]):
            from exg_emotion.models.classical_v1.rms_enable_gate import (
                for_auto_neutral_membership,
            )

            labels, rms_rows = [], []
            for w in batch:
                w32 = np.asarray(w, dtype=np.float32)
                # ANGER-LOW counts as Neutral for Auto membership (same as 2.16.1).
                lab = for_auto_neutral_membership(str(self.predict(w32).label).upper())
                labels.append(lab)
                rms_rows.append(
                    np.sqrt(np.mean(np.asarray(w, dtype=np.float64) ** 2, axis=1))
                )
            if not rms_rows:
                return [], np.zeros((0, 8), dtype=np.float64)
            return labels, np.vstack(rms_rows)

        result = auto_calibrate(
            None,
            wins,
            self._eq_ref_power,
            max_iters=max_iters,
            score_fn=score_fn,
            offset_mode=offset_mode,
        )
        self._power_offsets_uv2 = np.asarray(result.offsets_uv2, dtype=np.float64)
        self.last_calibration = {
            **result.summary_dict(),
            "recipe": "neutral_power_auto",
            "max_iters": max_iters,
            "offset_mode": offset_mode,
            "algorithm_version": ALGORITHM_VERSION,
            "n_windows": int(arr.shape[0]),
        }
        print(
            f"[cal] neutral_power_auto ok={result.ok} iters={result.iterations} "
            f"n_neutral={self.last_calibration.get('n_neutral_final')} "
            f"n_windows={arr.shape[0]}",
            flush=True,
        )

    def _set_floor_context(self, windows: np.ndarray) -> None:
        from exg_emotion.models.classical_v1.features import compute_rms_batch
        from exg_emotion.models.classical_v1.floor_baseline import (
            calibration_record,
            session_floor,
        )

        if not self._floor_stats:
            raise RuntimeError(
                "floor_baseline calibration requires floor_stats "
                "(load floor_stats.json with the release)."
            )
        rms = compute_rms_batch(windows)
        result = session_floor(rms, self._floor_stats)
        self._floor_baselines = np.asarray(result["baseline"], dtype=np.float64)
        names = list(self._floor_stats.get("rms_channels") or [])
        self.last_calibration = calibration_record(result, names or None)
        n_dead = int(np.sum(result["n_dead_windows"]))
        n_pop = sum(s == "population" for s in result["source"])
        print(
            f"[cal] floor n_windows={result['n_windows']} "
            f"n_dead={n_dead} n_population_channels={n_pop}",
            flush=True,
        )

    def _set_gated_prior_context(self, windows: np.ndarray) -> None:
        from exg_emotion.models.classical_v1.gated_prior import (
            gated_prior_stats,
            gated_scale_result,
            prior_weight,
        )

        if self._prior_rms is None or self._prior_wl is None:
            raise RuntimeError(
                "gated_prior calibration requires prior_rms / prior_wl "
                "(load prior_ratios.json with the release)."
            )
        g = gated_scale_result(windows, k=self._gate_k)
        rms_loc, rms_scale, wl_loc, wl_scale = gated_prior_stats(
            windows,
            self._prior_rms,
            self._prior_wl,
            k=self._gate_k,
            n0=self._prior_n0,
        )
        self._subject_mean = rms_loc
        self._subject_std = rms_scale
        self._subject_wl_mean = wl_loc
        self._subject_wl_std = wl_scale
        w = prior_weight(g["n_active_rms"], self._prior_n0)
        self.last_calibration = {
            "recipe": "gated_prior",
            "n_windows": int(g["n_windows"]),
            "n_expressive": int(g["n_expressive"]),
            "expressive_fraction": float(g["expressive_fraction"]),
            "prior_weight": float(w),
            "n_active_median": float(np.median(g["n_active_rms"])),
            "gate_k": self._gate_k,
            "n0": self._prior_n0,
        }
        print(
            f"[cal] expressive_fraction={g['expressive_fraction']:.3f} "
            f"prior_weight={w:.3f} n_active_median={float(np.median(g['n_active_rms'])):.1f} "
            f"n_windows={g['n_windows']}",
            flush=True,
        )

    def _window_features(self, samples: np.ndarray) -> np.ndarray:
        validate_input(
            samples,
            expected_channels=self._expected_channels,
            expected_samples=self._expected_samples,
        )

        # Apply channel sub-selection before feature extraction.
        # Extended models always use the full channel array (channel_indices=None).
        s = samples[self._channel_indices, :] if self._channel_indices is not None else samples

        if self._feature_set == "rms_zscore":
            if self._subject_mean is None:
                raise RuntimeError(
                    "rms_zscore model requires subject calibration before inference. "
                    "Call set_subject_context(windows) with this subject's windows first."
                )
            rms      = self._extract_fn(s, self._sample_rate_hz)  # raw RMS [n_active_ch]
            features = (rms - self._subject_mean) / (self._subject_std + 1e-12)

        elif self._feature_set == "extended_nm_a_floor":
            if self._floor_baselines is None:
                raise RuntimeError(
                    "extended_nm_a_floor requires subject calibration before inference. "
                    "Call set_subject_context(windows) with this subject's windows first."
                )
            from exg_emotion.models.classical_v1.features import (
                compute_extended_nm_a_floor_batch,
            )
            features = compute_extended_nm_a_floor_batch(
                s[np.newaxis, :, :],
                self._floor_baselines,
                fs=self._sample_rate_hz,
            )[0]

        elif self._feature_set in _EXTENDED_FAMILY:
            if self._subject_mean is None or self._subject_wl_mean is None:
                raise RuntimeError(
                    f"{self._feature_set} model requires subject calibration before inference. "
                    "Call set_subject_context(windows) with this subject's windows first."
                )
            from exg_emotion.models.classical_v1.features import (
                compute_rms_batch,
                compute_wl_batch,
                _compute_mdf_channel,
                compute_asymmetry_batch,
                compute_antagonist_corr_batch,
                compute_nm_ratio_batch,
            )
            # s is the full 8-channel window; shape [n_ch, n_samples]
            window_batch = s[np.newaxis, :, :]  # [1, n_ch, n_samples]

            # Amplitude-sensitive: RMS (all ch) + WL (EMG ch), subject-normalised
            rms_raw = np.sqrt(np.mean(s.astype(np.float64) ** 2, axis=1))  # [8]
            rms_norm = (rms_raw - self._subject_mean) / (self._subject_std + 1e-12)

            wl_raw  = np.sum(np.abs(np.diff(s[self._emg_indices, :].astype(np.float64), axis=1)), axis=1)  # [7]
            wl_norm = (wl_raw - self._subject_wl_mean) / (self._subject_wl_std + 1e-12)

            # Scale-free: MDF (EMG ch)
            mdf = np.array([
                _compute_mdf_channel(s[ch, :], self._sample_rate_hz)
                for ch in self._emg_indices
            ], dtype=np.float64)  # [7]

            # Scale-free: asymmetry and antagonist correlation
            asym = compute_asymmetry_batch(window_batch, self._zyg_l_idx, self._zyg_r_idx)[0]  # [1]
            corr = compute_antagonist_corr_batch(window_batch, self._ant_a_idx, self._ant_b_idx)[0]  # [1]

            features = np.concatenate([rms_norm, wl_norm, mdf, asym, corr])  # [24]

            # NM ratio(s) appended for the nm variants
            if self._feature_set == "extended_nm_ab":
                nm_a = compute_nm_ratio_batch(window_batch, self._nm_a_n_idx, self._nm_a_m_indices)[0]
                nm_b = compute_nm_ratio_batch(window_batch, self._nm_b_n_idx, self._nm_b_m_indices)[0]
                features = np.concatenate([features, nm_a, nm_b])  # [26]
            elif self._feature_set in ("extended_nm_a", "extended_nm_a_brow", "extended_nm_a_lp", "extended_nm_b"):
                nm = compute_nm_ratio_batch(window_batch, self._nm_n_idx, self._nm_m_indices)[0]  # [1]
                features = np.concatenate([features, nm])  # [25]
                if self._feature_set == "extended_nm_a_brow":
                    from exg_emotion.models.classical_v1.features import brow_balance_from_rms_z
                    brow = brow_balance_from_rms_z(rms_norm[np.newaxis, :])[0]
                    features = np.concatenate([features, brow])  # [27]
            if self._feature_set == "extended_nm_a_corr":
                nm = compute_nm_ratio_batch(window_batch, self._nm_n_idx, self._nm_m_indices)[0]
                corr_sr = compute_antagonist_corr_batch(window_batch, self._ant_a_idx, self._ant_c_idx)[0]
                corr_tr = compute_antagonist_corr_batch(window_batch, self._ant_a_idx, self._ant_d_idx)[0]
                features = np.concatenate([features, nm, corr_sr, corr_tr])  # [27]

            if self._feature_set == "extended_nm_a_relrms":
                from exg_emotion.models.classical_v1.features import (
                    compute_mdf_inband_batch,
                    compute_rel_rms_batch,
                    _MDF_BAND_INBAND,
                )
                # Rebuild with in-band MDF replacing the legacy MDF block
                mdf_inband = np.array([
                    _compute_mdf_channel(s[ch, :], self._sample_rate_hz, band=_MDF_BAND_INBAND)
                    for ch in self._emg_indices
                ], dtype=np.float64)  # [7]
                nm = compute_nm_ratio_batch(window_batch, self._nm_n_idx, self._nm_m_indices)[0]  # [1]
                rel = compute_rel_rms_batch(window_batch)[0]   # [8]
                # features currently = [rms_norm(8), wl_norm(7), mdf_legacy(7), asym(1), corr(1)] = 24
                # replace legacy mdf with in-band mdf
                features = np.concatenate([
                    rms_norm, wl_norm, mdf_inband, asym, corr,  # 24 (in-band MDF)
                    nm, rel,                                      # 1 + 8 = 9
                ])  # [33]

        else:
            features = self._extract_fn(s, self._sample_rate_hz)

        features_2d = features[np.newaxis, :]  # [1, n_features]
        return features_2d

    def _mean_channel_rms(self, samples: np.ndarray) -> float:
        """Mean across channels of per-channel RMS (same scalar as rms_mean)."""
        s = np.asarray(samples, dtype=np.float64)
        if self._channel_indices is not None:
            s = s[self._channel_indices]
        rms = np.sqrt(np.mean(s ** 2, axis=1))
        return float(np.mean(rms))

    # ------------------------------------------------------------------
    # RMS enable gate (tunable at runtime — 2.16.4+)
    # ------------------------------------------------------------------

    def get_rms_enable_thresholds(self) -> dict[str, float]:
        """Copy of current per-emotion mean-RMS enable floors (µV).

        ``NEUTRAL`` is always allowed (floor 0). Emotions absent from the map
        are not gated. Lowering a floor increases sensitivity for that emotion.
        """
        return {k: float(v) for k, v in self._rms_enable_thresholds.items()}

    def get_default_rms_enable_thresholds(self) -> dict[str, float]:
        """Package defaults loaded with the release (before runtime overrides)."""
        return {k: float(v) for k, v in self._rms_enable_thresholds_default.items()}

    def set_rms_enable_thresholds(
        self,
        thresholds: dict[str, float] | None = None,
        *,
        merge: bool = True,
        **per_emotion: float,
    ) -> dict[str, float]:
        """Set per-emotion enable floors (mean channel-RMS, µV).

        Parameters
        ----------
        thresholds:
            Mapping of public emotion name → minimum mean RMS to emit that
            label. ``None`` with only ``per_emotion`` kwargs is allowed.
        merge:
            If True (default), update only the keys provided and keep other
            emotions' floors. If False, replace the whole map with the
            provided keys (plus any kwargs).
        **per_emotion:
            Convenience kwargs, e.g. ``ANGER=3.55``, ``HAPPINESS=8.0``.

        Returns
        -------
        dict
            The active threshold map after the update.
        """
        updates = {str(k).upper(): float(v) for k, v in dict(thresholds or {}).items()}
        updates.update({str(k).upper(): float(v) for k, v in per_emotion.items()})
        if "ANGER-LOW" in updates:
            raise ValueError(
                "ANGER-LOW is a gate emission label, not an enable key; "
                "tune ANGER instead"
            )
        if merge:
            current = dict(self._rms_enable_thresholds)
            current.update(updates)
            self._rms_enable_thresholds = current
        else:
            self._rms_enable_thresholds = updates
        return self.get_rms_enable_thresholds()

    def reset_rms_enable_thresholds(self) -> dict[str, float]:
        """Restore enable floors to the values shipped with this release."""
        self._rms_enable_thresholds = dict(self._rms_enable_thresholds_default)
        return self.get_rms_enable_thresholds()

    def get_rms_under_gate_labels(self) -> dict[str, str]:
        """Copy of under-threshold rewrite map (e.g. ``{\"ANGER\": \"ANGER-LOW\"}``)."""
        return dict(self._rms_under_gate_labels)

    def set_rms_under_gate_labels(
        self,
        mapping: dict[str, str] | None = None,
        *,
        merge: bool = True,
        **per_emotion: str,
    ) -> dict[str, str]:
        """Set what to emit when mean RMS is below an emotion's enable floor.

        Default for unmapped emotions is ``NEUTRAL``. 2.16.3+ ships
        ``ANGER → ANGER-LOW``.
        """
        updates = {str(k).upper(): str(v) for k, v in dict(mapping or {}).items()}
        updates.update({str(k).upper(): str(v) for k, v in per_emotion.items()})
        if merge:
            current = dict(self._rms_under_gate_labels)
            current.update(updates)
            self._rms_under_gate_labels = current
        else:
            self._rms_under_gate_labels = updates
        return self.get_rms_under_gate_labels()

    def reset_rms_under_gate_labels(self) -> dict[str, str]:
        """Restore under-gate rewrite map to the release default."""
        self._rms_under_gate_labels = dict(self._rms_under_gate_labels_default)
        return self.get_rms_under_gate_labels()

    def _apply_rms_enable_gate(
        self,
        pred: EmotionPrediction,
        mean_rms: float,
    ) -> EmotionPrediction:
        """Rewrite under-threshold labels (Neutral, or ANGER-LOW when configured)."""
        if not self._rms_enable_thresholds:
            return pred
        raw = str(pred.label)
        if raw.upper() == "ANGER-LOW":
            return pred
        pub = _public_emotion_label(raw)
        if pub == "NEUTRAL":
            return pred
        thr = self._rms_enable_thresholds.get(pub)
        if thr is None or mean_rms >= float(thr):
            return pred
        emitted = str(self._rms_under_gate_labels.get(pub, "NEUTRAL"))
        reason = (
            f"{pub} disabled at mean_rms={mean_rms:.4g} "
            f"(enable threshold {float(thr):.4g}); emitted {emitted}"
        )
        return EmotionPrediction(
            label=emitted,
            probabilities=pred.probabilities,
            model_name=pred.model_name,
            model_version=pred.model_version,
            quality=pred.quality,
            usable=pred.usable,
            reason=reason,
            low_confidence=True,
            fear_suppressed=pred.fear_suppressed,
        )

    def _to_prediction(self, label: str, probabilities: dict) -> EmotionPrediction:
        if self._merge_contempt:
            label, probabilities = merge_contempt_output(label, probabilities)
        fear_suppressed = False
        low_confidence = False
        reason = None
        if self._suppress_fear and label == "FEAR":
            ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
            for alt, _p in ranked:
                if alt != "FEAR":
                    label = alt
                    fear_suppressed = True
                    low_confidence = True
                    reason = (
                        "fear is not emitted as a standalone label "
                        "(posed-only class, recall near chance)"
                    )
                    break
        return EmotionPrediction(
            label=label,
            probabilities=probabilities,
            model_name=self._name,
            model_version=self._version,
            low_confidence=low_confidence,
            fear_suppressed=fear_suppressed,
            reason=reason,
        )

    def predict(self, samples: np.ndarray) -> EmotionPrediction:
        """Classify one EXG window."""
        if self._power_offsets_uv2 is not None:
            from exg_emotion.models.classical_v1.neutral_power_auto import apply_eq_window

            samples = apply_eq_window(samples, self._power_offsets_uv2)
        features_2d = self._window_features(samples)
        proba = self._pipeline.predict_proba(features_2d)[0]
        pred_idx = int(np.argmax(proba))
        pred_label = self._labels[pred_idx]
        if self._specialist_pipeline is not None:
            order = np.argsort(proba)
            top2 = {self._labels[int(order[-1])], self._labels[int(order[-2])]}
            if top2 == _AS_PAIR:
                spec = self._specialist_pipeline.predict_proba(features_2d)[0]
                spec_labels = self._specialist_labels or [
                    str(c) for c in self._specialist_pipeline.named_steps["classifier"].classes_
                ]
                pred_label = spec_labels[int(np.argmax(spec))]
                merged = dict(zip(self._labels, proba.tolist()))
                for name, p in zip(spec_labels, spec.tolist()):
                    if name in merged:
                        merged[name] = float(p)
                out = self._to_prediction(pred_label, merged)
                return self._apply_rms_enable_gate(out, self._mean_channel_rms(samples))
        out = self._to_prediction(pred_label, dict(zip(self._labels, proba.tolist())))
        return self._apply_rms_enable_gate(out, self._mean_channel_rms(samples))

    # ------------------------------------------------------------------
    # Factories
    # ------------------------------------------------------------------

    @classmethod
    def from_release_dir(
        cls,
        release_dir: str | Path,
        *,
        variant: str | None = None,
    ) -> "ClassicalEmotionModel":
        """Load a released model from its artifact directory.

        Expects the standard layout::

            releases/<name>/<version>/
                manifest.json
                labels.json
                pipeline.joblib          # normal / 2 s (default)
                pipeline_short.joblib    # optional short / 1 s

        Parameters
        ----------
        variant:
            ``None`` / ``"normal"`` loads ``pipeline.joblib`` (2 s).
            ``"short"`` loads ``pipeline_short.joblib`` (1 s) when shipped.
        """
        import joblib

        release_dir = Path(release_dir)
        manifest = json.loads((release_dir / "manifest.json").read_text())
        variant_key = (variant or "normal").strip().lower()
        if variant_key in ("", "normal", "default"):
            pipeline_name = "pipeline.joblib"
            input_spec = dict(manifest.get("input", {}))
        elif variant_key == "short":
            variants = manifest.get("variants") or {}
            short_meta = variants.get("short") or {}
            pipeline_name = str(short_meta.get("pipeline", "pipeline_short.joblib"))
            input_spec = dict(manifest.get("input", {}))
            input_spec["window_samples"] = int(
                short_meta.get("window_samples", 250)
            )
            if "sample_rate_hz" in short_meta:
                input_spec["sample_rate_hz"] = short_meta["sample_rate_hz"]
        else:
            raise ValueError(
                f"unknown release variant {variant!r}; expected 'normal' or 'short'"
            )

        pipeline_path = release_dir / pipeline_name
        if not pipeline_path.is_file():
            raise FileNotFoundError(
                f"missing {pipeline_path.name} for variant={variant_key!r} in {release_dir}"
            )
        pipeline = joblib.load(pipeline_path)

        # sklearn fits classifiers with alphabetically-sorted classes_.
        # That ordering must be used as the label list so that predict_proba
        # column indices align with self._labels indices.  labels.json is a
        # human-readable cross-check but must never override clf.classes_.
        clf = pipeline.named_steps.get("classifier")
        if clf is not None and hasattr(clf, "classes_"):
            labels = [str(c) for c in clf.classes_]
        else:
            labels = json.loads((release_dir / "labels.json").read_text())

        ch_names = input_spec.get("channels")

        # Read feature_set and channel selection from config.json
        feature_set    = "full"
        channel_indices: Optional[List[int]] = None
        has_laterals = (
            "CONTEMPT_LEFT" in labels and "CONTEMPT_RIGHT" in labels
        )
        # Production default: merge laterality after classification when the
        # 9-way head was trained with CONTEMPT_LEFT / CONTEMPT_RIGHT.
        merge_contempt = has_laterals
        config_path = release_dir / "config.json"
        if config_path.exists():
            config_data    = json.loads(config_path.read_text())
            feature_set    = config_data.get("feature_set", "full")
            in_channels    = config_data.get("input_channels", [])
            drop_channels  = config_data.get("drop_channels", [])
            if "merge_contempt" in config_data:
                merge_contempt = bool(config_data["merge_contempt"])
            amplitude_calibration = str(config_data.get("amplitude_calibration", "mean_std"))
            gate_k = float(config_data.get("gate_k", 2.0))
            prior_n0 = float(config_data.get("prior_n0", 10.0))
            suppress_fear = bool(config_data.get("suppress_fear", False))
            rms_enable_thresholds = config_data.get("rms_enable_thresholds")
            rms_enable_preset = config_data.get("rms_enable_preset")
            rms_under_gate_labels = config_data.get("rms_under_gate_labels")
            neutral_power_auto = config_data.get("neutral_power_auto")
            # Extended family models manage their own channel selection internally;
            # never set channel_indices for them.
            if feature_set not in _EXTENDED_FAMILY and drop_channels and in_channels:
                drop_set       = set(drop_channels)
                channel_indices = [
                    i for i, ch in enumerate(in_channels) if ch not in drop_set
                ]
        else:
            amplitude_calibration = "mean_std"
            gate_k = 2.0
            prior_n0 = 10.0
            suppress_fear = False
            rms_enable_thresholds = None
            rms_enable_preset = None
            rms_under_gate_labels = None
            neutral_power_auto = None

        floor_stats = None
        floor_path = release_dir / "floor_stats.json"
        if floor_path.exists():
            from exg_emotion.models.classical_v1.floor_baseline import load_floor_table

            floor_stats = load_floor_table(floor_path)
        if feature_set == "extended_nm_a_floor" and floor_stats is None:
            raise RuntimeError(
                f"extended_nm_a_floor release is missing {floor_path.name}"
            )

        prior_rms = prior_wl = None
        prior_path = release_dir / "prior_ratios.json"
        if prior_path.exists():
            from exg_emotion.models.classical_v1.gated_prior import load_prior_table

            table = load_prior_table(prior_path)
            prior_rms = table["prior_rms"]
            prior_wl = table["prior_wl"]
            gate_k = float(table.get("gate_k", gate_k))
            prior_n0 = float(table.get("n0", prior_n0))

        # Optional sidecar (preferred for 2.15+) — overrides config embed if present.
        thr_path = release_dir / "rms_enable_thresholds.json"
        if thr_path.exists():
            thr_payload = json.loads(thr_path.read_text(encoding="utf-8"))
            rms_enable_thresholds = thr_payload.get(
                "enable_min_mean_rms", thr_payload
            )

        eq_ref_power = None
        eq_path = release_dir / "eq_reference_neutral.json"
        if eq_path.exists():
            from exg_emotion.models.classical_v1.neutral_power_auto import (
                load_reference,
                reference_power,
            )

            eq_ref_power = reference_power(load_reference(eq_path))
        if neutral_power_auto and eq_ref_power is None:
            raise RuntimeError(
                f"neutral_power_auto release is missing {eq_path.name}"
            )

        model = cls(
            pipeline=pipeline,
            labels=labels,
            name=manifest["name"],
            version=manifest["version"],
            expected_channels=len(ch_names) if ch_names else 8,
            expected_samples=input_spec.get("window_samples", 500),
            channel_names=ch_names,
            sample_rate_hz=float(input_spec.get("sample_rate_hz", 250)),
            feature_set=feature_set,
            channel_indices=channel_indices,
            merge_contempt=merge_contempt,
            amplitude_calibration=amplitude_calibration,
            prior_rms=prior_rms,
            prior_wl=prior_wl,
            gate_k=gate_k,
            prior_n0=prior_n0,
            suppress_fear=suppress_fear,
            floor_stats=floor_stats,
            rms_enable_thresholds=rms_enable_thresholds,
            rms_enable_preset=rms_enable_preset,
            rms_under_gate_labels=rms_under_gate_labels,
            neutral_power_auto=neutral_power_auto,
            eq_ref_power=eq_ref_power,
        )
        spec_path = release_dir / "specialist.joblib"
        if spec_path.exists():
            model._specialist_pipeline = joblib.load(spec_path)
            spec_labels_path = release_dir / "specialist_labels.json"
            if spec_labels_path.exists():
                model._specialist_labels = json.loads(spec_labels_path.read_text(encoding="utf-8"))
        return model


# Stage-1 gate labels and leaf groups for the hierarchical classifier.
GATE_NEUTRAL = "NEUTRAL"
GATE_SMILE = "SMILE"          # happiness + contempt L/R
GATE_NEGATIVE = "NEGATIVE"    # anger, surprise, fear, sadness, disgust

SMILE_LEAVES = ("HAPPINESS", "CONTEMPT_LEFT", "CONTEMPT_RIGHT")
NEGATIVE_LEAVES = ("ANGER", "SURPRISE", "FEAR", "SADNESS", "DISGUST")

_LEAF_TO_GATE = {
    "NEUTRAL": GATE_NEUTRAL,
    **{lbl: GATE_SMILE for lbl in SMILE_LEAVES},
    **{lbl: GATE_NEGATIVE for lbl in NEGATIVE_LEAVES},
}


class HierarchicalClassicalModel(ClassicalEmotionModel):
    """Three-head logreg: 3-way gate, then smile/contempt and negative specialists.

    Stage 1 predicts NEUTRAL / SMILE / NEGATIVE.
    Stage 2a (SMILE) predicts HAPPINESS / CONTEMPT_LEFT / CONTEMPT_RIGHT.
    Stage 2b (NEGATIVE) predicts ANGER / SURPRISE / FEAR / SADNESS / DISGUST.
    """

    def __init__(
        self,
        stage1,
        stage2a,
        stage2b,
        leaf_labels: List[str],
        **kwargs,
    ) -> None:
        super().__init__(pipeline=stage1, labels=list(leaf_labels), **kwargs)
        self._stage1 = stage1
        self._stage2a = stage2a
        self._stage2b = stage2b
        self._checkpoint = {
            "architecture": "hierarchical",
            "stage1": stage1,
            "stage2a": stage2a,
            "stage2b": stage2b,
        }

    def predict(self, samples: np.ndarray) -> EmotionPrediction:
        features_2d = self._window_features(samples)
        p1 = self._stage1.predict_proba(features_2d)[0]
        gate_classes = list(self._stage1.named_steps["classifier"].classes_)
        gate_proba = dict(zip(gate_classes, p1.tolist()))
        gate = gate_classes[int(np.argmax(p1))]

        leaf_probs = {lbl: 0.0 for lbl in self._labels}

        if gate == GATE_NEUTRAL:
            leaf_probs["NEUTRAL"] = gate_proba.get(GATE_NEUTRAL, 0.0)
            pred_label = "NEUTRAL"
        elif gate == GATE_SMILE:
            p2 = self._stage2a.predict_proba(features_2d)[0]
            c2 = list(self._stage2a.named_steps["classifier"].classes_)
            gmass = gate_proba.get(GATE_SMILE, 0.0)
            for cls, p in zip(c2, p2.tolist()):
                if cls in leaf_probs:
                    leaf_probs[cls] = gmass * p
            pred_label = c2[int(np.argmax(p2))]
        else:
            p2 = self._stage2b.predict_proba(features_2d)[0]
            c2 = list(self._stage2b.named_steps["classifier"].classes_)
            gmass = gate_proba.get(GATE_NEGATIVE, 0.0)
            for cls, p in zip(c2, p2.tolist()):
                if cls in leaf_probs:
                    leaf_probs[cls] = gmass * p
            pred_label = c2[int(np.argmax(p2))]

        # Keep NEUTRAL probability from the gate as well
        if "NEUTRAL" in leaf_probs and gate != GATE_NEUTRAL:
            leaf_probs["NEUTRAL"] = gate_proba.get(GATE_NEUTRAL, 0.0)

        return self._to_prediction(pred_label, leaf_probs)
