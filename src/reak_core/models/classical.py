# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RE-AK Technologies Inc.
"""
Classical-emotion releases (2.5.0 through 2.19.0) as :class:`EmotionModel`.

Each release ships its own ``exg_emotion`` runtime, and its ``pipeline.joblib`` references that
package by name. Loading a release therefore puts its folder first on ``sys.path`` and evicts any
``exg_emotion`` module loaded from another release, exactly as NucleusKit and Prime do, so the
release code that runs is the code the model was exported with.

Per-subject calibration depends on the release: 2.5.0 / 2.6.0 need :meth:`set_subject_context`
before the first :meth:`predict`; 2.8.0 needs it for the floor baseline; 2.9.0 and 2.10.0 need it
for the session-neutral p20 (their live path is the release's causal update, driven by
``reak_core.online``); 2.16.1+ need it for Neutral power Auto (recording-level offsets);
2.7.0, 2.11.0–2.15.0 are calibration-free (2.15.0 adds an RMS enable gate only). 2.16.3+ may emit
``ANGER-LOW``; the wrapper collapses that to public ``Anger`` and keeps the raw string on
``emitted_label`` for feature files. 2.16.4 exposes runtime RMS enable-floor tuning on this
wrapper. Call :meth:`reset` between recordings.

Author(s):
    RE-AK Technologies Inc., Fall 2026
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from reak_core.constants import CHANNEL_NAMES
from reak_core.models.base import EMOTION_COLUMNS, EmotionModel, EmotionWindowResult, ModelInfo
from reak_core.models.registry import Release

_LABEL_MAP: dict[str, str] = {col.upper(): col for col in EMOTION_COLUMNS}
_ANGER_LOW = "ANGER-LOW"
_TEMPORAL_EEG_IDX = 4  # EAR_R carries the temporal EEG and is excluded from WL and MDF
_EMG_CHANNELS = tuple(c for i, c in enumerate(CHANNEL_NAMES) if i != _TEMPORAL_EEG_IDX)

FEATURE_COLUMNS: list[str] = (
    [f"rms_{c}" for c in CHANNEL_NAMES]
    + [f"wl_{c}" for c in _EMG_CHANNELS]
    + [f"mdf_{c}" for c in _EMG_CHANNELS]
    + ["zyg_asymmetry", "ant_corr", "nm_ratio_a"]
)
"""Names of the 25 ``extended_nm_a`` features written to ``emotionClassifierInputs.csv``."""


def _is_release_path(path: str) -> bool:
    try:
        folder = Path(path)
    except (OSError, TypeError, ValueError):
        return False
    return (folder / "exg_emotion").is_dir() and (folder / "manifest.json").is_file()


def _activate(release_dir: Path) -> None:
    """Make ``release_dir``'s ``exg_emotion`` the one Python imports."""
    for name in list(sys.modules):
        if name == "exg_emotion" or name.startswith("exg_emotion."):
            del sys.modules[name]
    sys.path[:] = [p for p in sys.path if not _is_release_path(p)]
    sys.path.insert(0, str(release_dir.resolve()))


def _feature_columns_for(feature_set: str) -> list[str]:
    """Column names for ``emotionClassifierInputs.csv`` for the active release's feature set."""
    if feature_set == "extended_nm_a_rmsunit":
        from exg_emotion.models.classical_v1.features import (  # type: ignore[import-not-found]
            RMSUNIT_FEATURE_NAMES,
        )

        return list(RMSUNIT_FEATURE_NAMES)
    if feature_set == "extended_nm_a_floor":
        from exg_emotion.models.classical_v1.features import (  # type: ignore[import-not-found]
            FLOOR_FEATURE_NAMES,
        )

        return list(FLOOR_FEATURE_NAMES)
    # 2.9.0 / 2.10.0 (session_neutral_log_rms) use the same 25 columns as extended_nm_a:
    # log(RMS) - N, log(WL) - N, then the scale-free block.
    return list(FEATURE_COLUMNS)


class _SessionNeutralPredictor:
    """``SessionNeutralModel`` behind the ``Predictor`` surface used by the wrapper."""

    def __init__(self, model) -> None:  # noqa: ANN001
        self._model = model

    def set_subject_context(self, windows: np.ndarray) -> None:
        self._model.set_subject_context(windows)

    def predict(self, samples: np.ndarray):  # noqa: ANN201
        return self._model.predict(samples)


def _session_neutral_features(model):  # noqa: ANN001
    """Feature vector of one window, using the release's own session-neutral functions.

    Bound at load time so a later release activation cannot replace them.
    """
    from exg_emotion.analysis.session_neutral_290 import (  # type: ignore[import-not-found]
        amplitude_block,
        assemble,
        clip_amplitude,
        scale_free_block,
    )

    def features(samples: np.ndarray) -> np.ndarray:
        window = np.asarray(samples, dtype=np.float64)
        clipped, _ = clip_amplitude(window.reshape(1, *window.shape), model.ood_log_rms)
        vector = assemble(
            amplitude_block(clipped, model.n_rms.reshape(1, -1), model.n_wl.reshape(1, -1)),
            scale_free_block(clipped),
        )
        return np.asarray(vector[0], dtype=np.float64)

    return features


def _normalize_variant(variant: str | None) -> str:
    key = (variant or "normal").strip().lower()
    if key in ("", "normal", "default"):
        return "normal"
    if key == "short":
        return "short"
    raise ValueError(f"unknown release variant {variant!r}; expected 'normal' or 'short'")


def _window_samples_for(release: Release, variant: str) -> int:
    if variant == "short":
        short = (release.manifest.get("variants") or {}).get("short") or {}
        if not short:
            short = (release.config().get("variants") or {}).get("short") or {}
        return int(short.get("window_samples") or 250)
    return int(release.config().get("window_samples") or 500)


class ClassicalReleaseModel(EmotionModel):
    """A classical-emotion release loaded from its folder."""

    def __init__(
        self,
        predictor,
        release: Release,
        feature_fn=None,
        *,
        variant: str = "normal",
        window_samples: int = 500,
        step_samples: int = 125,
    ) -> None:  # noqa: ANN001
        self._predictor = predictor
        self._feature_fn = feature_fn
        self.release = release
        self.variant = variant
        self.window_samples = int(window_samples)
        self.step_samples = int(step_samples)
        feature_set = str(release.config().get("feature_set", ""))
        self.info = ModelInfo(
            key=release.key,
            name=release.name,
            version=release.version,
            feature_set=feature_set,
            kind="classical",
            release_dir=release.path,
            extra={"variant": variant, "window_samples": self.window_samples, "step_samples": self.step_samples},
        )
        self.preprocess = release.preprocess()
        self.postprocess = release.postprocess()
        self.feature_columns = _feature_columns_for(feature_set)

    @classmethod
    def load(cls, release: Release, *, variant: str | None = None) -> ClassicalReleaseModel:
        from reak_core.femg.signal import STEP_SAMPLES
        from reak_core.models.registry import release_has_short

        variant_key = _normalize_variant(variant)
        if variant_key == "short" and not release_has_short(release):
            raise ValueError(f"{release.key} has no short (1 s) variant")
        window_samples = _window_samples_for(release, variant_key)
        _activate(release.path)
        impl = str(release.manifest.get("runtime", {}).get("implementation", ""))
        if impl.endswith(":SessionNeutralModel"):
            if variant_key != "normal":
                raise ValueError(f"{release.key} SessionNeutralModel has no variant={variant_key!r}")
            from exg_emotion.models.classical_v1.session_neutral import (  # type: ignore[import-not-found]
                SessionNeutralModel,
            )

            model = SessionNeutralModel.from_release_dir(release.path)
            return cls(
                _SessionNeutralPredictor(model),
                release,
                feature_fn=_session_neutral_features(model),
                variant=variant_key,
                window_samples=window_samples,
                step_samples=STEP_SAMPLES,
            )
        from exg_emotion.runtime.predictor import Predictor  # type: ignore[import-not-found]

        if variant_key == "short":
            predictor = Predictor.from_release_dir(release.path, variant="short")
        else:
            predictor = Predictor.from_release_dir(release.path)
        return cls(
            predictor,
            release,
            variant=variant_key,
            window_samples=window_samples,
            step_samples=STEP_SAMPLES,
        )

    def reset(self) -> None:
        inner = self._predictor._model
        if hasattr(inner, "reset_causal"):
            inner.reset_causal()
            return
        inner._subject_mean = None
        inner._subject_std = None
        inner._subject_wl_mean = None
        inner._subject_wl_std = None
        if hasattr(inner, "_floor_baselines"):
            inner._floor_baselines = None
        if hasattr(inner, "_power_offsets_uv2"):
            inner._power_offsets_uv2 = None
        if hasattr(inner, "last_calibration"):
            inner.last_calibration = None

    def set_subject_context(self, windows: np.ndarray) -> None:
        self._predictor.set_subject_context(windows)

    # -- Online calibration (reak_core.online) ------------------------------------------------------

    @property
    def amplitude_calibration(self) -> str:
        """``"gated_prior"`` (2.6.0), ``"floor_baseline"`` (2.8.0), ``"session_neutral_p20"`` (2.9.0 / 2.10.0),
        ``"neutral_power_auto"`` (2.16.1+), ``"none"`` (2.7.0 / 2.11.0–2.15.0), or ``"mean_std"``.
        """
        config = self.release.config()
        npa = config.get("neutral_power_auto")
        if isinstance(npa, dict) and npa.get("enabled"):
            return "neutral_power_auto"
        inner = self._predictor._model
        declared = getattr(inner, "_amplitude_calibration", None)
        if declared:
            return str(declared)
        return str(config.get("amplitude_calibration") or "mean_std")

    @property
    def emg_indices(self) -> list[int]:
        """Hardware indexes of the EMG channels used by the WL block (7 channels)."""
        return [i for i in range(len(CHANNEL_NAMES)) if i != _TEMPORAL_EEG_IDX]

    def gated_prior_stats(self, rms: np.ndarray, wl: np.ndarray) -> tuple[np.ndarray, ...]:
        """Release's gated-p95 + prior calibration computed from per-window RMS ``(n, 8)`` and WL ``(n, 7)``.

        Same math as ``set_subject_context`` on the windows these features came from; it is the release's
        own code, so online and offline calibrations stay consistent. Returns ``(rms_loc, rms_scale,
        wl_loc, wl_scale)``.
        """
        from exg_emotion.models.classical_v1.gated_prior import (  # type: ignore[import-not-found]
            _gated_p95_block,
            apply_prior,
        )

        inner = self._predictor._model
        rms_loc, _, n_rms, p95_rms = _gated_p95_block(np.asarray(rms, dtype=np.float64), inner._gate_k)
        wl_loc, _, n_wl, p95_wl = _gated_p95_block(np.asarray(wl, dtype=np.float64), inner._gate_k)
        gated = {
            "n_active_rms": n_rms,
            "n_active_wl": n_wl,
            "rest_rms": rms_loc,
            "rest_wl": wl_loc,
            "p95_rms": p95_rms,
            "p95_wl": p95_wl,
        }
        return apply_prior(gated, inner._prior_rms, inner._prior_wl, n0=inner._prior_n0)

    def set_amplitude_stats(
        self, rms_loc: np.ndarray, rms_scale: np.ndarray, wl_loc: np.ndarray, wl_scale: np.ndarray
    ) -> None:
        """Inject per-subject RMS / WL location and scale (replaces :meth:`set_subject_context`)."""
        inner = self._predictor._model
        if hasattr(inner, "reset_causal"):
            return
        if hasattr(inner, "set_amplitude_stats"):
            inner.set_amplitude_stats(rms_loc, rms_scale, wl_loc, wl_scale)
            return
        # 2.5.0 has no setter; its features use the same attributes as (x - mean) / (std + 1e-12).
        inner._subject_mean = np.asarray(rms_loc, dtype=np.float64)
        inner._subject_std = np.asarray(rms_scale, dtype=np.float64)
        inner._subject_wl_mean = np.asarray(wl_loc, dtype=np.float64)
        inner._subject_wl_std = np.asarray(wl_scale, dtype=np.float64)

    # -- Runtime RMS enable gate (2.16.4+) ----------------------------------------------------------

    def get_rms_enable_thresholds(self) -> dict[str, float]:
        fn = getattr(self._predictor, "get_rms_enable_thresholds", None)
        return dict(fn()) if fn is not None else {}

    def get_default_rms_enable_thresholds(self) -> dict[str, float]:
        fn = getattr(self._predictor, "get_default_rms_enable_thresholds", None)
        return dict(fn()) if fn is not None else {}

    def set_rms_enable_thresholds(
        self,
        thresholds: dict[str, float] | None = None,
        *,
        merge: bool = True,
        **per_emotion: float,
    ) -> dict[str, float]:
        fn = getattr(self._predictor, "set_rms_enable_thresholds", None)
        if fn is None:
            raise AttributeError(f"{self.info.key} does not support RMS enable tuning")
        return dict(fn(thresholds, merge=merge, **per_emotion))

    def reset_rms_enable_thresholds(self) -> dict[str, float]:
        fn = getattr(self._predictor, "reset_rms_enable_thresholds", None)
        if fn is None:
            raise AttributeError(f"{self.info.key} does not support RMS enable tuning")
        return dict(fn())

    def get_rms_under_gate_labels(self) -> dict[str, str]:
        fn = getattr(self._predictor, "get_rms_under_gate_labels", None)
        return dict(fn()) if fn is not None else {}

    def set_rms_under_gate_labels(
        self,
        mapping: dict[str, str] | None = None,
        *,
        merge: bool = True,
        **per_emotion: str,
    ) -> dict[str, str]:
        fn = getattr(self._predictor, "set_rms_under_gate_labels", None)
        if fn is None:
            raise AttributeError(f"{self.info.key} does not support under-gate tuning")
        return dict(fn(mapping, merge=merge, **per_emotion))

    def reset_rms_under_gate_labels(self) -> dict[str, str]:
        fn = getattr(self._predictor, "reset_rms_under_gate_labels", None)
        if fn is None:
            raise AttributeError(f"{self.info.key} does not support under-gate tuning")
        return dict(fn())

    def predict(self, samples: np.ndarray) -> EmotionWindowResult:
        prediction = self._predictor.predict(samples)
        probabilities = {_LABEL_MAP.get(k, k.title()): float(v) for k, v in prediction.probabilities.items()}
        raw = str(prediction.label).upper()
        emitted_label: str | None = None
        if raw == _ANGER_LOW:
            # Stack public label stays Anger; raw ANGER-LOW is kept for feature files only.
            emitted_label = _ANGER_LOW
            label = "Anger"
        else:
            label = _LABEL_MAP.get(prediction.label, prediction.label.title())
        channel_rms = np.sqrt(np.mean(np.asarray(samples, dtype=np.float64) ** 2, axis=1))
        try:
            if self._feature_fn is not None:
                features = np.asarray(self._feature_fn(samples), dtype=np.float64)
            else:
                features = np.asarray(self._predictor._model._window_features(samples)[0], dtype=np.float64)
        except Exception:  # noqa: BLE001 — features are diagnostic only
            features = np.full(len(self.feature_columns), np.nan)
        return EmotionWindowResult(
            probabilities=probabilities,
            label=label,
            confidence=float(probabilities.get(label, 0.0)),
            channel_rms=channel_rms,
            model_features=features,
            emitted_label=emitted_label,
        )

    def predict_ungated(self, samples: np.ndarray) -> EmotionWindowResult:
        """Predict with RMS enable floors cleared so the intensity product sees ungated labels.

        Temporarily replaces enable floors with an empty map (``_apply_rms_enable_gate`` no-ops),
        then restores the previous floors. Releases without a gate API fall through to
        :meth:`predict`.
        """
        setter = getattr(self, "set_rms_enable_thresholds", None)
        getter = getattr(self, "get_rms_enable_thresholds", None)
        if setter is None or getter is None:
            return self.predict(samples)
        try:
            previous = dict(getter())
        except Exception:  # noqa: BLE001
            return self.predict(samples)
        if not previous:
            return self.predict(samples)
        try:
            setter({}, merge=False)
            return self.predict(samples)
        finally:
            setter(previous, merge=False)
