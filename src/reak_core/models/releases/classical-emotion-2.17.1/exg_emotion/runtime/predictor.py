"""Thin production predictor: load once, call repeatedly.

This is the recommended entry point for any application that wants to run
EXG emotion classification without caring which model family is active.

Usage
-----
>>> from exg_emotion.runtime.predictor import Predictor
>>> predictor = Predictor.from_registry("releases/", model="production")
>>> prediction = predictor.predict(window)  # window: np.ndarray [8, 500]
>>> print(prediction.label)
>>> print(prediction.probabilities)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from exg_emotion.core.interfaces import EmotionModel
from exg_emotion.core.types import EmotionPrediction
from exg_emotion.runtime.registry import ModelRegistry


class Predictor:
    """Single-model predictor facade.

    Parameters
    ----------
    model:
        A loaded EmotionModel instance.
    """

    def __init__(self, model: EmotionModel) -> None:
        self._model = model

    @property
    def model_name(self) -> str:
        return self._model.name

    @property
    def model_version(self) -> str:
        return self._model.version

    def set_subject_context(self, windows: np.ndarray) -> None:
        """Calibrate per-subject normalisation stats (required for extended_nm_a).

        Parameters
        ----------
        windows:
            Shape ``[n_windows, n_channels, n_samples]`` for this subject.
        """
        fn = getattr(self._model, "set_subject_context", None)
        if fn is None:
            return
        fn(windows)

    @property
    def last_calibration(self) -> Optional[dict]:
        """Session regime logged at the last ``set_subject_context`` call."""
        return getattr(self._model, "last_calibration", None)

    def get_rms_enable_thresholds(self) -> dict[str, float]:
        """Current per-emotion RMS enable floors (µV). Empty if unsupported."""
        fn = getattr(self._model, "get_rms_enable_thresholds", None)
        return fn() if fn is not None else {}

    def get_default_rms_enable_thresholds(self) -> dict[str, float]:
        """Release-default enable floors (before runtime overrides)."""
        fn = getattr(self._model, "get_default_rms_enable_thresholds", None)
        return fn() if fn is not None else {}

    def set_rms_enable_thresholds(
        self,
        thresholds: dict[str, float] | None = None,
        *,
        merge: bool = True,
        **per_emotion: float,
    ) -> dict[str, float]:
        """Tune per-emotion enable floors at runtime (no refit).

        Lower threshold → more sensitive for that emotion. Example::

            pred.set_rms_enable_thresholds(ANGER=3.55)
            pred.set_rms_enable_thresholds({\"HAPPINESS\": 8.0, \"SADNESS\": 6.0})
        """
        fn = getattr(self._model, "set_rms_enable_thresholds", None)
        if fn is None:
            raise AttributeError(
                f"{type(self._model).__name__} does not support RMS enable tuning"
            )
        return fn(thresholds, merge=merge, **per_emotion)

    def reset_rms_enable_thresholds(self) -> dict[str, float]:
        """Restore enable floors to the values shipped with this release."""
        fn = getattr(self._model, "reset_rms_enable_thresholds", None)
        if fn is None:
            raise AttributeError(
                f"{type(self._model).__name__} does not support RMS enable tuning"
            )
        return fn()

    def get_rms_under_gate_labels(self) -> dict[str, str]:
        """Under-threshold rewrite map (e.g. ANGER → ANGER-LOW)."""
        fn = getattr(self._model, "get_rms_under_gate_labels", None)
        return fn() if fn is not None else {}

    def set_rms_under_gate_labels(
        self,
        mapping: dict[str, str] | None = None,
        *,
        merge: bool = True,
        **per_emotion: str,
    ) -> dict[str, str]:
        """Tune under-gate emission labels at runtime."""
        fn = getattr(self._model, "set_rms_under_gate_labels", None)
        if fn is None:
            raise AttributeError(
                f"{type(self._model).__name__} does not support under-gate tuning"
            )
        return fn(mapping, merge=merge, **per_emotion)

    def reset_rms_under_gate_labels(self) -> dict[str, str]:
        """Restore under-gate rewrite map to the release default."""
        fn = getattr(self._model, "reset_rms_under_gate_labels", None)
        if fn is None:
            raise AttributeError(
                f"{type(self._model).__name__} does not support under-gate tuning"
            )
        return fn()

    def predict(self, samples: np.ndarray) -> EmotionPrediction:
        """Classify one EXG window.

        Parameters
        ----------
        samples:
            Float32 array of shape ``[n_channels, n_samples]``.

        Returns
        -------
        EmotionPrediction
        """
        return self._model.predict(samples)

    # ------------------------------------------------------------------
    # Factories
    # ------------------------------------------------------------------

    @classmethod
    def from_registry(
        cls,
        releases_dir: str | Path,
        model: str = "production",
        version: Optional[str] = None,
    ) -> "Predictor":
        """Load a model through the registry and return a ready Predictor.

        Parameters
        ----------
        releases_dir:
            Path to the ``releases/`` directory.
        model:
            Model name or alias (e.g. ``"production"``).
        version:
            Optional explicit version; skips alias lookup when given.
        """
        registry = ModelRegistry(releases_dir)
        loaded = registry.load(model, version)
        return cls(loaded)

    @classmethod
    def from_release_dir(
        cls,
        release_dir: str | Path,
        *,
        variant: str | None = None,
    ) -> "Predictor":
        """Load directly from a release artifact directory.

        Parameters
        ----------
        release_dir:
            Path to ``releases/<name>/<version>/``.
        variant:
            ``None`` / ``"normal"`` → 2 s ``pipeline.joblib`` (default).
            ``"short"`` → 1 s ``pipeline_short.joblib`` when present.
        """
        from exg_emotion.runtime.loader import load_from_dir
        return cls(load_from_dir(release_dir, variant=variant))
