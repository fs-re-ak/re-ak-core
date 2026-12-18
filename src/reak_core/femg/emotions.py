# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RE-AK Technologies Inc.
"""
Emotion inference from fEMG.

Outputs (decision D10):

- ``results/Emotions.csv``: one column per emotion on the 2 Hz timebase. For 2.19.0+ intensity
  releases this is CDF intensity from ungated labels (``E=I``, ``Neutral=1−I``); older releases
  keep probabilities or one-hot of the gated label. ``NULL`` for null windows. Produced by the
  normal (2.0 s) form. Window timestamps are the centre of each analysis window (median sample time).
- ``features/emotions/emotionClassifierInputs.csv``: per classified window, the features, the raw
  classifier label and confidence, the raw per-channel RMS (``HEAD_*_RMS``, µV) and
  ``HighRmsArtifact``.
- ``features/emotions/intensity.csv``: intensity-product sidecar (ungated / filled label, artefact,
  ``rms_mean``, ``mdf_mean``, ``intensity``) when the release ships a CDF.
- ``features/emotions/rmsSignals.csv``: raw per-channel RMS of every window (NaN for null windows).
- ``features/emotions/avgRms.csv`` and ``relabeled-samples.csv``: heuristic diagnostics.
- ``features/emotions/feature_set.json``: descriptor of the feature columns of
  ``emotionClassifierInputs.csv`` (:func:`reak_core.femg.feature_set.feature_set_descriptor`).
- ``features/emotions/scoring_model.json``: what a server needs to equalize the stored vectors and
  score them again (:func:`reak_core.femg.equalizer.scoring_spec`), when the model supports it.
- ``features/emotions_short/``: same file names as ``features/emotions/`` plus ``Emotions.csv``, for
  the short (1.0 s window, 0.5 s hop) form when the release ships it.
- ``results/emotion_model.json``: the model that produced the outputs (the only results sidecar).

Author(s):
    RE-AK Technologies Inc., Fall 2026
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from reak_core.constants import N_CHANNELS, OUTPUT_RMS_COLUMNS
from reak_core.femg import heuristics
from reak_core.femg.equalizer import scoring_spec
from reak_core.femg.feature_set import feature_set_descriptor
from reak_core.femg.intensity import (
    IntensityCdf,
    fill_labels,
    intensity_for_label,
    intensity_row,
    is_artefact,
    neutral_intensity_inverted,
    public_label,
    release_has_intensity,
    window_mdf_mean,
    window_rms_mean,
)
from reak_core.femg.signal import STEP_SAMPLES, WINDOW_SAMPLES, prepare, windows
from reak_core.io.exg import load_exg
from reak_core.models import EMOTION_COLUMNS, EmotionModel, load_model
from reak_core.models.base import EmotionWindowResult
from reak_core.models.registry import release_has_short
from reak_core.sync.resample import snap_to_timebase

logger = logging.getLogger(__name__)

EMOTIONS_CSV = os.path.join("results", "Emotions.csv")
SIDECAR = os.path.join("results", "emotion_model.json")
EMOTIONS_DIR = os.path.join("features", "emotions")
EMOTIONS_SHORT_DIR = os.path.join("features", "emotions_short")
CLASSIFIER_INPUTS = os.path.join(EMOTIONS_DIR, "emotionClassifierInputs.csv")
RMS_SIGNALS = os.path.join(EMOTIONS_DIR, "rmsSignals.csv")
AVG_RMS = os.path.join(EMOTIONS_DIR, "avgRms.csv")
RELABELED = os.path.join(EMOTIONS_DIR, "relabeled-samples.csv")
INTENSITY_CSV = "intensity.csv"
FEATURE_SET = os.path.join(EMOTIONS_DIR, "feature_set.json")
SCORING_MODEL = os.path.join(EMOTIONS_DIR, "scoring_model.json")
_LEGACY_SIDECAR = os.path.join(EMOTIONS_DIR, "model_info.json")

RMS_COLUMNS = list(OUTPUT_RMS_COLUMNS)
_INTENSITY_COLUMNS = [
    "Timestamp",
    "UngatedLabel",
    "Artefact",
    "FilledLabel",
    "rms_mean",
    "mdf_mean",
    "intensity",
    "neutral_intensity_inverted",
]


@dataclass
class EmotionRun:
    """Summary of one emotion computation."""

    model: str
    windows: int
    null_windows: int
    relabeled_high_rms: int
    relabeled_low_confidence: int
    skipped: bool = False
    short_windows: int = 0
    short_null_windows: int = 0


def _is_anger_low(result: EmotionWindowResult) -> bool:
    return (result.emitted_label or "").upper() == "ANGER-LOW"


def _feature_label(result: EmotionWindowResult) -> str:
    """Label written to ``PredictedLabel`` (keeps raw ``ANGER-LOW`` when present)."""
    if _is_anger_low(result):
        return "ANGER-LOW"
    return result.label


def _intensities(result: EmotionWindowResult, one_hot: bool) -> list[float]:
    # 2.16.3: under-gate Anger is ANGER-LOW in features; Emotions/live get a soft 8-way split.
    if _is_anger_low(result):
        return [0.5 if c in ("Anger", "Neutral") else 0.0 for c in EMOTION_COLUMNS]
    if not one_hot:
        return [float(result.probabilities.get(c, 0.0)) for c in EMOTION_COLUMNS]
    winner = result.label
    if winner not in EMOTION_COLUMNS:
        winner = max(EMOTION_COLUMNS, key=lambda c: float(result.probabilities.get(c, 0.0)))
    return [1.0 if c == winner else 0.0 for c in EMOTION_COLUMNS]


def _confidence(result: EmotionWindowResult, one_hot: bool) -> float:
    """Confidence used by the heuristics and written as ``PredictedConfidence`` (Prime behaviour, D8).

    One-hot releases (2.6.0) report the probability of the emitted label. Others report the highest
    class probability: in 2.5.0 the label is chosen among 9 classes before CONTEMPT_LEFT / RIGHT are
    merged, so it is not always the class with the highest merged probability.
    """
    if one_hot:
        return float(result.probabilities.get(result.label, max(result.probabilities.values())))
    return float(max(result.probabilities.values()))


def outputs_are_current(session_root: str, model_key: str) -> bool:
    """True when the emotion outputs exist and the sidecar names ``model_key``."""
    needed = (EMOTIONS_CSV, CLASSIFIER_INPUTS, RMS_SIGNALS, SIDECAR)
    if not all(os.path.isfile(os.path.join(session_root, p)) for p in needed):
        return False
    try:
        with open(os.path.join(session_root, SIDECAR), encoding="utf-8") as fh:
            return json.load(fh).get("model") == model_key
    except (OSError, json.JSONDecodeError, AttributeError):
        return False


def short_outputs_are_current(session_root: str) -> bool:
    """True when the short-form feature tree looks complete."""
    needed = (
        os.path.join(EMOTIONS_SHORT_DIR, "Emotions.csv"),
        os.path.join(EMOTIONS_SHORT_DIR, "emotionClassifierInputs.csv"),
        os.path.join(EMOTIONS_SHORT_DIR, "rmsSignals.csv"),
        os.path.join(EMOTIONS_SHORT_DIR, "feature_set.json"),
    )
    return all(os.path.isfile(os.path.join(session_root, p)) for p in needed)


def write_sidecar(session_root: str, model: EmotionModel, *, short: bool = False) -> None:
    info = model.info
    sidecar = {
        "model": info.key,
        "model_name": info.name,
        "model_version": info.version,
        "feature_set": info.feature_set,
        "kind": info.kind,
    }
    if short:
        sidecar["short_variant"] = True
        sidecar["short_feature_dir"] = EMOTIONS_SHORT_DIR.replace("\\", "/")
    os.makedirs(os.path.join(session_root, "results"), exist_ok=True)
    with open(os.path.join(session_root, SIDECAR), "w", encoding="utf-8") as fh:
        json.dump(sidecar, fh, indent=2)
    legacy = os.path.join(session_root, _LEGACY_SIDECAR)
    if os.path.isfile(legacy):
        os.remove(legacy)


def write_feature_set(session_root: str, model: EmotionModel, *, features_dir: str = EMOTIONS_DIR) -> None:
    """Write the descriptor of the feature columns of ``emotionClassifierInputs.csv``."""
    os.makedirs(os.path.join(session_root, features_dir), exist_ok=True)
    path = os.path.join(session_root, features_dir, "feature_set.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(feature_set_descriptor(model), fh, indent=2)


def write_scoring_model(session_root: str, model: EmotionModel, *, features_dir: str = EMOTIONS_DIR) -> None:
    """Write the equalizer scoring spec of ``model``, or remove a stale one when it has none."""
    path = os.path.join(session_root, features_dir, "scoring_model.json")
    spec = scoring_spec(model)
    if spec is None:
        if os.path.isfile(path):
            os.remove(path)
        return
    os.makedirs(os.path.join(session_root, features_dir), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2)


def _model_uses_intensity(model: EmotionModel) -> bool:
    if getattr(model.postprocess, "intensity_product", False):
        return True
    release_dir = model.info.release_dir
    if release_dir is None and hasattr(model, "release"):
        release_dir = model.release.path
    return release_has_intensity(release_dir)


def _load_intensity_cdf(model: EmotionModel) -> IntensityCdf:
    release_dir = model.info.release_dir
    if release_dir is None and hasattr(model, "release"):
        release_dir = model.release.path
    if release_dir is None:
        raise FileNotFoundError(f"{model.info.key}: intensity CDF path unknown")
    return IntensityCdf.load(Path(release_dir) / "intensity_rms_cdf.npz")


def _predict_window(model: EmotionModel, samples: np.ndarray, *, ungated: bool) -> EmotionWindowResult:
    if ungated:
        predict_ungated = getattr(model, "predict_ungated", None)
        if callable(predict_ungated):
            return predict_ungated(samples)
    return model.predict(samples)


def _classify_recording(
    model: EmotionModel,
    filtered: np.ndarray,
    timestamps: np.ndarray,
    *,
    window: int,
    step: int,
    post,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None, int, int]:
    """Run one form over the filtered recording.

    Returns emotion, inputs, labels after the heuristics, rms, relabeled, optional intensity sidecar,
    n_win, n_null. Intensity releases skip the heuristics: their labels are the classifier's.
    """
    all_windows = list(windows(filtered, timestamps, window=window, step=step))
    empty_intensity = pd.DataFrame(columns=_INTENSITY_COLUMNS)
    if not all_windows:
        return (
            pd.DataFrame(columns=["Timestamp"] + EMOTION_COLUMNS),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(columns=["Timestamp"] + RMS_COLUMNS),
            pd.DataFrame(columns=["Timestamp"] + heuristics.AUDIT_COLUMNS),
            empty_intensity,
            0,
            0,
        )

    model.reset()
    valid = [w.samples for w in all_windows if not w.is_null]
    if valid:
        model.set_subject_context(np.stack(valid))
    else:
        logger.warning("No valid window for subject calibration (%s)", getattr(model, "variant", "normal"))

    use_intensity = _model_uses_intensity(model)
    cdf = _load_intensity_cdf(model) if use_intensity else None

    emotion_rows, rms_rows, model_rows = [], [], []
    ungated_labels: list[str] = []
    artefact_flags: list[bool] = []
    rms_means: list[float] = []
    mdf_means: list[float] = []
    valid_timestamps: list[float] = []
    valid_positions: list[int] = []

    for window_row in all_windows:
        if window_row.is_null:
            emotion_rows.append([window_row.timestamp] + [np.nan] * len(EMOTION_COLUMNS))
            rms_rows.append([window_row.timestamp] + [np.nan] * N_CHANNELS)
            continue
        result = _predict_window(model, window_row.samples, ungated=use_intensity)
        rms_rows.append([window_row.timestamp] + result.channel_rms.tolist())
        model_rows.append(
            [window_row.timestamp]
            + result.model_features.tolist()
            + [_feature_label(result), _confidence(result, post.one_hot)]
            + result.channel_rms.tolist()
        )
        if use_intensity:
            label = public_label(result)
            rms_mean = window_rms_mean(result, model.feature_columns)
            mdf_mean = window_mdf_mean(result, model.feature_columns)
            ungated_labels.append(label)
            artefact_flags.append(is_artefact(rms_mean, mdf_mean))
            rms_means.append(rms_mean)
            mdf_means.append(mdf_mean)
            valid_timestamps.append(float(window_row.timestamp))
            valid_positions.append(len(emotion_rows))
            emotion_rows.append([window_row.timestamp] + [np.nan] * len(EMOTION_COLUMNS))  # filled below
        else:
            emotion_rows.append([window_row.timestamp] + _intensities(result, post.one_hot))

    intensity_df: pd.DataFrame | None = None
    if use_intensity and cdf is not None:
        filled = fill_labels(
            np.asarray(valid_timestamps, dtype=np.float64),
            ungated_labels,
            np.asarray(artefact_flags, dtype=bool),
            causal=False,
        )
        intensity_rows = []
        for i, pos in enumerate(valid_positions):
            intensity = intensity_for_label(cdf, filled[i], rms_means[i])
            emotion_rows[pos] = [emotion_rows[pos][0]] + intensity_row(filled[i], intensity)
            intensity_rows.append(
                [
                    emotion_rows[pos][0],
                    ungated_labels[i],
                    bool(artefact_flags[i]),
                    filled[i],
                    rms_means[i],
                    mdf_means[i],
                    intensity,
                    neutral_intensity_inverted(cdf, rms_means[i]),
                ]
            )
        intensity_df = pd.DataFrame(intensity_rows, columns=_INTENSITY_COLUMNS)

    emo_df = pd.DataFrame(emotion_rows, columns=["Timestamp"] + EMOTION_COLUMNS)
    inputs_columns = ["Timestamp"] + model.feature_columns + ["PredictedLabel", "PredictedConfidence"] + RMS_COLUMNS
    inputs_df = pd.DataFrame(model_rows, columns=inputs_columns)
    if not inputs_df.empty:
        inputs_df["HighRmsArtifact"] = inputs_df[RMS_COLUMNS].sum(axis=1).gt(post.high_rms_threshold_uv).to_numpy()

    model_df = (
        inputs_df[["Timestamp"] + RMS_COLUMNS + ["PredictedLabel", "PredictedConfidence"]].copy()
        if not inputs_df.empty
        else pd.DataFrame(columns=["Timestamp"] + RMS_COLUMNS + ["PredictedLabel", "PredictedConfidence"])
    )
    audit = []
    # Intensity product uses its own artefact fill; skip the legacy sum-RMS 200 µV relabel.
    if (not use_intensity) and post.high_rms_enabled and not model_df.empty:
        model_df, emo_df, rel = heuristics.apply_high_rms(
            model_df, emo_df, RMS_COLUMNS, post.high_rms_threshold_uv, post.high_rms_max_gap_windows
        )
        audit.append(rel)
    if (not use_intensity) and post.low_confidence_enabled and not model_df.empty:
        model_df, emo_df, rel = heuristics.apply_low_confidence(model_df, emo_df, post.low_confidence_threshold)
        audit.append(rel)
    non_empty = [a for a in audit if not a.empty]
    relabeled = (
        pd.concat(non_empty, ignore_index=True)
        if non_empty
        else pd.DataFrame(columns=list(model_df.columns) + heuristics.AUDIT_COLUMNS)
    )
    rms_df = pd.DataFrame(np.asarray(rms_rows, dtype=float), columns=["Timestamp"] + RMS_COLUMNS)
    n_null = sum(1 for w in all_windows if w.is_null)
    return emo_df, inputs_df, model_df, rms_df, relabeled, intensity_df, len(all_windows), n_null


def _write_feature_tree(
    session_root: str,
    features_dir: str,
    model: EmotionModel,
    emo_df: pd.DataFrame,
    inputs_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    rms_df: pd.DataFrame,
    relabeled: pd.DataFrame,
    *,
    write_emotions_csv: bool,
    intensity_df: pd.DataFrame | None = None,
) -> None:
    out = os.path.join(session_root, features_dir)
    os.makedirs(out, exist_ok=True)
    inputs_df.to_csv(os.path.join(out, "emotionClassifierInputs.csv"), index=False)
    rms_df.to_csv(os.path.join(out, "rmsSignals.csv"), index=False)
    relabeled.to_csv(os.path.join(out, "relabeled-samples.csv"), index=False)
    intensity_path = os.path.join(out, INTENSITY_CSV)
    if intensity_df is not None and not intensity_df.empty:
        intensity_df.to_csv(intensity_path, index=False)
    elif os.path.isfile(intensity_path):
        os.remove(intensity_path)
    # Labels after the heuristics, as in Emotions.csv (raw ones: emotionClassifierInputs.csv).
    if not labels_df.empty:
        avg_src = labels_df[["Timestamp", "PredictedLabel", "PredictedConfidence"]].copy()
        avg_src.insert(1, "AvgRMS", labels_df[RMS_COLUMNS].mean(axis=1))
    else:
        avg_src = pd.DataFrame(columns=["Timestamp", "AvgRMS", "PredictedLabel", "PredictedConfidence"])
    avg_src.to_csv(os.path.join(out, "avgRms.csv"), index=False)
    if write_emotions_csv:
        snap_to_timebase(emo_df).to_csv(os.path.join(out, "Emotions.csv"), na_rep="NULL", index=False)
    write_feature_set(session_root, model, features_dir=features_dir)
    write_scoring_model(session_root, model, features_dir=features_dir)


def _run_short_pass(
    session_root: str,
    model_key: str,
    filtered: np.ndarray,
    timestamps: np.ndarray,
    post_overrides: dict,
) -> tuple[int, int]:
    short_model = load_model(model_key, variant="short")
    post = short_model.postprocess.with_overrides(**post_overrides)
    window = int(getattr(short_model, "window_samples", 250))
    step = int(getattr(short_model, "step_samples", STEP_SAMPLES))
    emo_df, inputs_df, labels_df, rms_df, relabeled, intensity_df, n_win, n_null = _classify_recording(
        short_model, filtered, timestamps, window=window, step=step, post=post
    )
    if n_win == 0:
        logger.error("Recording too short for a 1.0 s short-form window")
        return 0, 0
    _write_feature_tree(
        session_root,
        EMOTIONS_SHORT_DIR,
        short_model,
        emo_df,
        inputs_df,
        labels_df,
        rms_df,
        relabeled,
        write_emotions_csv=True,
        intensity_df=intensity_df,
    )
    logger.info("Short emotions with %s: %d windows, %d null", model_key, n_win, n_null)
    return n_win, n_null


def compute_emotions(
    session_root: str,
    model: str | EmotionModel | None = None,
    *,
    force: bool = False,
    high_rms_threshold_uv: float | None = None,
    high_rms_max_gap_windows: int | None = None,
    low_confidence_threshold: float | None = None,
    high_rms_enabled: bool | None = None,
    low_confidence_enabled: bool | None = None,
) -> EmotionRun | None:
    """Compute and write the emotion outputs of a session.

    ``model`` is a model key or alias (default ``standard-latest`` → 2.19.0) or a loaded model.
    The post-processing parameters override the release defaults (decision D8). Existing outputs
    produced by the same model are kept unless ``force`` is set. When the release ships a short
    form, that pass is also written under ``features/emotions_short/``. Intensity-product releases
    (2.19.0+) write CDF intensity rows and skip the legacy sum-RMS relabel. Returns ``None`` when
    the session has no usable EXG.
    """
    if not isinstance(model, EmotionModel):
        model = load_model(model)
    post_overrides = {
        "high_rms_threshold_uv": high_rms_threshold_uv,
        "high_rms_max_gap_windows": high_rms_max_gap_windows,
        "low_confidence_threshold": low_confidence_threshold,
        "high_rms_enabled": high_rms_enabled,
        "low_confidence_enabled": low_confidence_enabled,
    }
    post = model.postprocess.with_overrides(**post_overrides)
    has_short = False
    if hasattr(model, "release"):
        has_short = release_has_short(model.release)
    elif model.info.release_dir is not None:
        has_short = (model.info.release_dir / "pipeline_short.joblib").is_file()

    if not force and outputs_are_current(session_root, model.info.key):
        logger.info("Emotion outputs of %s already present, skipping", model.info.key)
        if not os.path.isfile(os.path.join(session_root, FEATURE_SET)):
            write_feature_set(session_root, model)
        if not os.path.isfile(os.path.join(session_root, SCORING_MODEL)):
            write_scoring_model(session_root, model)
        short_windows = short_null = 0
        if has_short and (force or not short_outputs_are_current(session_root)):
            recording = load_exg(session_root)
            if recording is not None and recording.data.ndim == 2 and recording.data.shape[1] == N_CHANNELS:
                filtered, _ = prepare(recording.data, model.preprocess)
                short_windows, short_null = _run_short_pass(
                    session_root, model.info.key, filtered, recording.timestamps, post_overrides
                )
                write_sidecar(session_root, model, short=True)
        return EmotionRun(
            model.info.key,
            0,
            0,
            0,
            0,
            skipped=True,
            short_windows=short_windows,
            short_null_windows=short_null,
        )

    recording = load_exg(session_root)
    if recording is None:
        return None
    if recording.data.ndim != 2 or recording.data.shape[1] != N_CHANNELS:
        logger.error("Expected %d EXG channels, got shape %s", N_CHANNELS, recording.data.shape)
        return None

    filtered, _ = prepare(recording.data, model.preprocess)
    window = int(getattr(model, "window_samples", WINDOW_SAMPLES))
    step = int(getattr(model, "step_samples", STEP_SAMPLES))
    emo_df, inputs_df, labels_df, rms_df, relabeled, intensity_df, n_win, n_null = _classify_recording(
        model, filtered, recording.timestamps, window=window, step=step, post=post
    )
    if n_win == 0:
        logger.error("Recording too short for a 2.0 s window")
        return None

    os.makedirs(os.path.join(session_root, "results"), exist_ok=True)
    _write_feature_tree(
        session_root,
        EMOTIONS_DIR,
        model,
        emo_df,
        inputs_df,
        labels_df,
        rms_df,
        relabeled,
        write_emotions_csv=False,
        intensity_df=intensity_df,
    )
    snap_to_timebase(emo_df).to_csv(os.path.join(session_root, EMOTIONS_CSV), na_rep="NULL", index=False)

    short_windows = short_null = 0
    if has_short:
        short_windows, short_null = _run_short_pass(
            session_root, model.info.key, filtered, recording.timestamps, post_overrides
        )

    write_sidecar(session_root, model, short=bool(has_short and short_windows))
    reasons = relabeled["RelabelReason"] if "RelabelReason" in relabeled else pd.Series(dtype=str)
    run = EmotionRun(
        model=model.info.key,
        windows=n_win,
        null_windows=n_null,
        relabeled_high_rms=int(reasons.astype(str).str.startswith("high_rms").sum()),
        relabeled_low_confidence=int((reasons == "low_confidence").sum()),
        short_windows=short_windows,
        short_null_windows=short_null,
    )
    logger.info(
        "Emotions with %s: %d windows, %d null, %d high-RMS and %d low-confidence relabels",
        run.model,
        run.windows,
        run.null_windows,
        run.relabeled_high_rms,
        run.relabeled_low_confidence,
    )
    return run
