# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RE-AK Technologies Inc.
"""Tests of reak_core.models and reak_core.femg (D6, D7, D8, D9, D10, D24)."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from reak_core.constants import FULL_SCALE_UV, OUTPUT_RMS_COLUMNS
from reak_core.femg import compute_emotions, interpolate_invalid, prepare, windows
from reak_core.femg.feature_set import feature_set_descriptor
from reak_core.io import Session, invalid_mask, load_exg
from reak_core.models import (
    DEFAULT_MODEL,
    EMOTION_COLUMNS,
    PreprocessSpec,
    ReleaseIntegrityError,
    available_models,
    builtin_releases,
    load_model,
    resolve_key,
)


def test_default_model_and_aliases():
    assert resolve_key(None) == DEFAULT_MODEL == "classical-emotion-2.19.0"
    assert resolve_key("standard-latest") == "classical-emotion-2.19.0"
    assert resolve_key("classical-emotion") == "classical-emotion-2.5.0"
    short = load_model("classical-emotion-2.19.0", variant="short")
    assert short.variant == "short" and short.window_samples == 250 and short.step_samples == 125
    normal = load_model("classical-emotion-2.19.0")
    assert getattr(normal, "variant", "normal") == "normal" and normal.window_samples == 500
    assert normal.postprocess.intensity_product
    assert {
        "classical-emotion-2.5.0",
        "classical-emotion-2.6.0",
        "classical-emotion-2.7.0",
        "classical-emotion-2.8.0",
        "classical-emotion-2.9.0",
        "classical-emotion-2.10.0",
        "classical-emotion-2.11.0",
        "classical-emotion-2.12.0",
        "classical-emotion-2.13.0",
        "classical-emotion-2.14.0",
        "classical-emotion-2.15.0",
        "classical-emotion-2.16.1",
        "classical-emotion-2.16.3",
        "classical-emotion-2.16.4",
        "classical-emotion-2.17.0",
        "classical-emotion-2.17.1",
        "classical-emotion-2.19.0",
    } <= set(available_models())


@pytest.mark.parametrize(
    "key",
    [
        "classical-emotion-2.5.0",
        "classical-emotion-2.6.0",
        "classical-emotion-2.7.0",
        "classical-emotion-2.8.0",
        "classical-emotion-2.9.0",
        "classical-emotion-2.10.0",
        "classical-emotion-2.11.0",
        "classical-emotion-2.12.0",
        "classical-emotion-2.13.0",
        "classical-emotion-2.14.0",
        "classical-emotion-2.15.0",
        "classical-emotion-2.16.1",
        "classical-emotion-2.16.3",
        "classical-emotion-2.16.4",
        "classical-emotion-2.17.0",
        "classical-emotion-2.17.1",
        "classical-emotion-2.19.0",
    ],
)
def test_releases_verify_and_declare_sklearn(key):
    release = builtin_releases()[key]
    release.verify()
    assert release.manifest["sklearn_version"] == "1.6.1"


def test_tampered_release_is_rejected(tmp_path):
    release = builtin_releases()["classical-emotion-2.6.0"]
    import shutil

    from reak_core.models.registry import Release

    copy = tmp_path / release.key
    shutil.copytree(release.path, copy)
    (copy / "labels.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ReleaseIntegrityError):
        Release(release.key, copy, release.manifest).verify()


def test_release_preprocessing_and_postprocessing():
    m25, m26 = load_model("classical-emotion-2.5.0"), load_model("classical-emotion-2.6.0")
    m27, m28 = load_model("classical-emotion-2.7.0"), load_model("classical-emotion-2.8.0")
    m29, m210 = load_model("classical-emotion-2.9.0"), load_model("classical-emotion-2.10.0")
    m211 = load_model("classical-emotion-2.11.0")
    m212, m213 = load_model("classical-emotion-2.12.0"), load_model("classical-emotion-2.13.0")
    m214 = load_model("classical-emotion-2.14.0")
    m215 = load_model("classical-emotion-2.15.0")
    m216 = load_model("classical-emotion-2.16.1")
    m2163 = load_model("classical-emotion-2.16.3")
    m2164 = load_model("classical-emotion-2.16.4")
    m217 = load_model("classical-emotion-2.17.0")
    m2171 = load_model("classical-emotion-2.17.1")
    m219 = load_model("classical-emotion-2.19.0")
    assert (m25.preprocess.bandpass_low, m25.preprocess.bandpass_high, m25.preprocess.notch_hz) == (15.0, 40.0, None)
    assert (m26.preprocess.bandpass_low, m26.preprocess.bandpass_high, m26.preprocess.notch_hz) == (20.0, 110.0, 60.0)
    assert (m27.preprocess.bandpass_low, m27.preprocess.bandpass_high, m27.preprocess.notch_hz) == (20.0, 110.0, 60.0)
    assert (m28.preprocess.bandpass_low, m28.preprocess.bandpass_high, m28.preprocess.notch_hz) == (20.0, 110.0, 60.0)
    assert (m29.preprocess.bandpass_low, m29.preprocess.bandpass_high, m29.preprocess.notch_hz) == (20.0, 110.0, 60.0)
    assert (m210.preprocess.bandpass_low, m210.preprocess.bandpass_high, m210.preprocess.notch_hz) == (
        20.0,
        110.0,
        60.0,
    )
    assert (m211.preprocess.bandpass_low, m211.preprocess.bandpass_high, m211.preprocess.notch_hz) == (
        20.0,
        110.0,
        60.0,
    )
    assert (m212.preprocess.bandpass_low, m212.preprocess.bandpass_high, m212.preprocess.notch_hz) == (
        20.0,
        110.0,
        60.0,
    )
    assert (m213.preprocess.bandpass_low, m213.preprocess.bandpass_high, m213.preprocess.notch_hz) == (
        20.0,
        110.0,
        60.0,
    )
    assert (m214.preprocess.bandpass_low, m214.preprocess.bandpass_high, m214.preprocess.notch_hz) == (
        20.0,
        110.0,
        60.0,
    )
    assert (m215.preprocess.bandpass_low, m215.preprocess.bandpass_high, m215.preprocess.notch_hz) == (
        20.0,
        110.0,
        60.0,
    )
    assert (m216.preprocess.bandpass_low, m216.preprocess.bandpass_high, m216.preprocess.notch_hz) == (
        20.0,
        110.0,
        60.0,
    )
    assert (m2163.preprocess.bandpass_low, m2163.preprocess.bandpass_high, m2163.preprocess.notch_hz) == (
        20.0,
        110.0,
        60.0,
    )
    assert (m2164.preprocess.bandpass_low, m2164.preprocess.bandpass_high, m2164.preprocess.notch_hz) == (
        20.0,
        110.0,
        60.0,
    )
    assert (m217.preprocess.bandpass_low, m217.preprocess.bandpass_high, m217.preprocess.notch_hz) == (
        20.0,
        110.0,
        60.0,
    )
    assert (m2171.preprocess.bandpass_low, m2171.preprocess.bandpass_high, m2171.preprocess.notch_hz) == (
        20.0,
        110.0,
        60.0,
    )
    assert (m219.preprocess.bandpass_low, m219.preprocess.bandpass_high, m219.preprocess.notch_hz) == (
        20.0,
        110.0,
        60.0,
    )
    assert not m25.postprocess.one_hot and m25.postprocess.low_confidence_enabled
    assert m26.postprocess.one_hot and not m26.postprocess.low_confidence_enabled
    assert m27.postprocess.one_hot and not m27.postprocess.low_confidence_enabled
    assert m28.postprocess.one_hot and not m28.postprocess.low_confidence_enabled
    assert m29.postprocess.one_hot and not m29.postprocess.low_confidence_enabled
    assert m210.postprocess.one_hot and not m210.postprocess.low_confidence_enabled
    assert m211.postprocess.one_hot and not m211.postprocess.low_confidence_enabled
    assert m212.postprocess.one_hot and not m212.postprocess.low_confidence_enabled
    assert m213.postprocess.one_hot and not m213.postprocess.low_confidence_enabled
    assert m214.postprocess.one_hot and not m214.postprocess.low_confidence_enabled
    assert m215.postprocess.one_hot and not m215.postprocess.low_confidence_enabled
    assert m216.postprocess.one_hot and not m216.postprocess.low_confidence_enabled
    assert m2163.postprocess.one_hot and not m2163.postprocess.low_confidence_enabled
    assert m2164.postprocess.one_hot and not m2164.postprocess.low_confidence_enabled
    assert m217.postprocess.one_hot and not m217.postprocess.low_confidence_enabled
    assert m2171.postprocess.one_hot and not m2171.postprocess.low_confidence_enabled
    assert m219.postprocess.one_hot and m219.postprocess.intensity_product
    assert not m2171.postprocess.intensity_product
    assert m25.postprocess.high_rms_threshold_uv == m26.postprocess.high_rms_threshold_uv == 200.0
    assert m27.postprocess.high_rms_threshold_uv == m28.postprocess.high_rms_threshold_uv == 200.0
    assert m29.postprocess.high_rms_threshold_uv == m210.postprocess.high_rms_threshold_uv == 200.0
    assert m211.postprocess.high_rms_threshold_uv == m212.postprocess.high_rms_threshold_uv == 200.0
    assert m213.postprocess.high_rms_threshold_uv == m214.postprocess.high_rms_threshold_uv == 200.0
    assert m215.postprocess.high_rms_threshold_uv == m216.postprocess.high_rms_threshold_uv == 200.0
    assert m2163.postprocess.high_rms_threshold_uv == m2164.postprocess.high_rms_threshold_uv == 200.0
    assert m217.postprocess.high_rms_threshold_uv == m2171.postprocess.high_rms_threshold_uv == 200.0
    assert m219.postprocess.high_rms_threshold_uv == 200.0
    assert m27.info.feature_set == "extended_nm_a_rmsunit" and len(m27.feature_columns) == 19
    assert m28.info.feature_set == "extended_nm_a_floor" and len(m28.feature_columns) == 27
    assert m29.info.feature_set == "session_neutral_log_rms" and len(m29.feature_columns) == 25
    assert m210.info.feature_set == "session_neutral_log_rms" and len(m210.feature_columns) == 25
    assert m211.info.feature_set == "extended_nm_a_rmsunit" and len(m211.feature_columns) == 19
    assert m212.info.feature_set == "extended_nm_a_rmsunit" and len(m212.feature_columns) == 19
    assert m213.info.feature_set == "extended_nm_a_rmsunit" and len(m213.feature_columns) == 19
    assert m214.info.feature_set == "extended_nm_a_rmsunit" and len(m214.feature_columns) == 19
    assert m215.info.feature_set == "extended_nm_a_rmsunit" and len(m215.feature_columns) == 19
    assert m216.info.feature_set == "extended_nm_a_rmsunit" and len(m216.feature_columns) == 19
    assert m2163.info.feature_set == "extended_nm_a_rmsunit" and len(m2163.feature_columns) == 19
    assert m2164.info.feature_set == "extended_nm_a_rmsunit" and len(m2164.feature_columns) == 19
    assert m217.info.feature_set == "extended_nm_a_rmsunit" and len(m217.feature_columns) == 19
    assert m2171.info.feature_set == "extended_nm_a_rmsunit" and len(m2171.feature_columns) == 19
    assert m29.amplitude_calibration == m210.amplitude_calibration == "session_neutral_p20"
    assert m211.amplitude_calibration == m212.amplitude_calibration == "none"
    assert m213.amplitude_calibration == m214.amplitude_calibration == "none"
    assert m215.amplitude_calibration == "none"
    assert m216.amplitude_calibration == m2163.amplitude_calibration == "neutral_power_auto"
    assert m2164.amplitude_calibration == "neutral_power_auto"
    assert m217.amplitude_calibration == m2171.amplitude_calibration == "neutral_power_auto"
    assert m2164.get_rms_enable_thresholds()
    assert m2163.get_rms_enable_thresholds() == {}
    assert m217.get_default_rms_enable_thresholds()
    assert m217.get_rms_enable_thresholds()["ANGER"] == m217.get_default_rms_enable_thresholds()["ANGER"]
    assert m217.get_rms_under_gate_labels() == {}
    assert m2171.get_default_rms_enable_thresholds()
    assert m2171.get_rms_enable_thresholds()["ANGER"] == m2171.get_default_rms_enable_thresholds()["ANGER"]
    assert m2171.get_rms_under_gate_labels() == {}


def test_interpolation_only_bridges_channels_with_valid_samples():
    data = np.array([[0.0, np.nan], [np.nan, np.nan], [2.0, np.nan]])
    out = interpolate_invalid(data, np.isnan(data))
    np.testing.assert_allclose(out[:, 0], [0.0, 1.0, 2.0])
    assert np.isnan(out[:, 1]).all()


def test_one_invalid_sample_voids_every_window_containing_it():
    rng = np.random.default_rng(1)
    raw = rng.normal(0, 10, (2000, 8))
    raw[1000, 3] = FULL_SCALE_UV
    filtered, mask = prepare(raw, PreprocessSpec())
    assert np.isnan(filtered[1000, 3]) and mask.sum() == 1
    ts = np.arange(2000) / 250.0
    nulls = [w for w in windows(filtered, ts) if w.is_null]
    covering = [s for s in range(0, 2000 - 500 + 1, 125) if s <= 1000 < s + 500]
    assert len(nulls) == len(covering) == 4


def _run(session_copy, case, model, **kwargs):
    root = session_copy(case)
    Session.open(root).prepare()
    return root, compute_emotions(root, model, **kwargs)


def test_outputs_and_schema(session_copy):
    root, run = _run(session_copy, "baseline", None)
    assert run.model == "classical-emotion-2.19.0" and run.windows == 297 and run.null_windows == 0
    emotions = pd.read_csv(os.path.join(root, "results", "Emotions.csv"), na_values=["NULL"])
    assert list(emotions.columns) == ["Timestamp"] + EMOTION_COLUMNS
    # intensity product (or Neutral=1): rows still sum to 1
    np.testing.assert_allclose(emotions[EMOTION_COLUMNS].dropna().sum(axis=1), 1.0, atol=1e-9)
    labeled = emotions[EMOTION_COLUMNS].dropna()
    # Intensity rows are Neutral=1 or E=I + Neutral=1-I (at most two non-zeros).
    assert (labeled.gt(0).sum(axis=1) <= 2).all()
    inputs = pd.read_csv(os.path.join(root, "features", "emotions", "emotionClassifierInputs.csv"))
    assert list(inputs.columns[-9:]) == list(OUTPUT_RMS_COLUMNS) + ["HighRmsArtifact"]
    assert inputs[list(OUTPUT_RMS_COLUMNS)].to_numpy().min() > 0.5  # raw µV, not L2-normalised
    assert len(inputs.columns[1:20]) == 19
    assert set(inputs["PredictedLabel"]).issubset(set(EMOTION_COLUMNS) | {"ANGER-LOW"})
    intensity = pd.read_csv(os.path.join(root, "features", "emotions", "intensity.csv"))
    assert {"UngatedLabel", "Artefact", "FilledLabel", "rms_mean", "mdf_mean", "intensity"} <= set(intensity.columns)
    assert len(intensity) == len(inputs)
    rms = pd.read_csv(os.path.join(root, "features", "emotions", "rmsSignals.csv"))
    assert list(rms.columns) == ["Timestamp"] + list(OUTPUT_RMS_COLUMNS) and len(rms) == 297
    with open(os.path.join(root, "results", "emotion_model.json"), encoding="utf-8") as fh:
        sidecar = json.load(fh)
    assert sidecar == {
        "model": "classical-emotion-2.19.0",
        "model_name": "classical-emotion",
        "model_version": "2.19.0",
        "feature_set": "extended_nm_a_rmsunit",
        "kind": "classical",
        "short_variant": True,
        "short_feature_dir": "features/emotions_short",
    }
    assert not os.path.exists(os.path.join(root, "features", "emotions", "model_info.json"))
    short_emo = pd.read_csv(os.path.join(root, "features", "emotions_short", "Emotions.csv"), na_values=["NULL"])
    assert list(short_emo.columns) == ["Timestamp"] + EMOTION_COLUMNS
    np.testing.assert_allclose(short_emo[EMOTION_COLUMNS].dropna().sum(axis=1), 1.0, atol=1e-9)
    short_inputs = pd.read_csv(os.path.join(root, "features", "emotions_short", "emotionClassifierInputs.csv"))
    assert len(short_inputs.columns[1:20]) == 19
    assert os.path.isfile(os.path.join(root, "features", "emotions_short", "intensity.csv"))
    with open(os.path.join(root, "features", "emotions_short", "feature_set.json"), encoding="utf-8") as fh:
        short_fs = json.load(fh)
    assert short_fs["window_ms"] == 1000 and short_fs["hop_ms"] == 500
    assert short_fs["producer"]["variant"] == "short"
    assert run.short_windows > 0 and run.short_null_windows == 0


def test_intensity_helpers_and_artefact_fill():
    from reak_core.femg.intensity import (
        fill_labels,
        intensity_row,
        is_artefact,
    )

    assert is_artefact(100.0, 40.0) and is_artefact(50.0, 35.0) and not is_artefact(50.0, 40.0)
    assert intensity_row("Neutral", 0.3) == [1.0 if c == "Neutral" else 0.0 for c in EMOTION_COLUMNS]
    row = intensity_row("Anger", 0.25)
    assert row[EMOTION_COLUMNS.index("Anger")] == pytest.approx(0.25)
    assert row[EMOTION_COLUMNS.index("Neutral")] == pytest.approx(0.75)
    assert sum(row) == pytest.approx(1.0)
    times = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 5.0])
    labels = ["Anger", "Happiness", "Anger", "Fear", "Sadness", "Disgust"]
    art = np.array([False, True, False, True, False, True])
    filled = fill_labels(times, labels, art, causal=False)
    assert filled[1] == "Anger"  # 0.5 equidistant to Anger@0 and Anger@1.0; argmin keeps the earlier
    assert filled[3] in ("Anger", "Sadness")
    assert filled[5] == "Sadness"  # gap 3.0 s ≤ 3.05 s
    times2 = np.array([0.0, 4.0])
    assert fill_labels(times2, ["Anger", "Fear"], np.array([False, True]))[1] == "Neutral"
    assert fill_labels(np.array([0.0, 1.0]), ["Anger", "Fear"], np.array([False, True]), causal=True)[1] == "Anger"


def test_existing_outputs_are_kept_unless_forced(session_copy):
    root, _ = _run(session_copy, "baseline", None)
    assert compute_emotions(root).skipped
    assert not compute_emotions(root, force=True).skipped
    assert not compute_emotions(root, "classical-emotion-2.5.0").skipped  # other model: recomputed


def test_feature_set_sidecar_matches_classifier_inputs(session_copy):
    root, _ = _run(session_copy, "baseline", None)
    with open(os.path.join(root, "features", "emotions", "feature_set.json"), encoding="utf-8") as fh:
        descriptor = json.load(fh)
    inputs = pd.read_csv(os.path.join(root, "features", "emotions", "emotionClassifierInputs.csv"))
    assert list(inputs.columns[1 : 1 + descriptor["dimension"]]) == descriptor["columns"]
    assert descriptor["dimension"] == 19 and descriptor["name"] == "extended_nm_a_rmsunit"
    assert descriptor["modality"] == "femg" and (descriptor["window_ms"], descriptor["hop_ms"]) == (2000, 500)
    assert descriptor["signature"] == feature_set_descriptor(load_model("standard-latest"))["signature"]


def test_feature_set_sidecar_is_added_to_existing_outputs(session_copy):
    root, _ = _run(session_copy, "baseline", None)
    sidecar = os.path.join(root, "features", "emotions", "feature_set.json")
    os.remove(sidecar)  # outputs written before feature_set.json existed
    assert compute_emotions(root).skipped
    assert os.path.isfile(sidecar)


_RELEASES = (
    "2.5.0",
    "2.6.0",
    "2.7.0",
    "2.9.0",
    "2.10.0",
    "2.11.0",
    "2.12.0",
    "2.13.0",
    "2.14.0",
    "2.15.0",
    "2.16.1",
    "2.16.3",
    "2.16.4",
    "2.17.0",
    "2.17.1",
    "2.19.0",
)


def test_feature_set_signature_tracks_extraction_not_name():
    sig = {k: feature_set_descriptor(load_model(f"classical-emotion-{k}"))["signature"] for k in _RELEASES}
    assert sig["2.11.0"] == sig["2.12.0"] == sig["2.13.0"] == sig["2.14.0"]  # same feature code and filters
    assert sig["2.7.0"] != sig["2.11.0"]  # same name, different feature code
    assert sig["2.5.0"] != sig["2.6.0"]  # same name, different filters and calibration
    assert sig["2.9.0"] != sig["2.10.0"]  # different session-neutral calibration code
    assert sig["2.15.0"] != sig["2.14.0"]  # RMS enable gate lives in model.py checksum
    assert sig["2.16.1"] != sig["2.15.0"]  # Neutral-power Auto changes extraction + model code
    assert sig["2.16.3"] != sig["2.16.1"]  # ANGER-LOW under-gate changes model / gate code
    assert sig["2.16.4"] != sig["2.16.3"]  # runtime gate API changes model / predictor code
    assert sig["2.17.0"] == sig["2.16.4"]  # same feature code; classifier weights / under-gate differ
    short_fs = feature_set_descriptor(load_model("classical-emotion-2.19.0", variant="short"))
    assert short_fs["window_ms"] == 1000 and short_fs["hop_ms"] == 500
    assert short_fs["signature"] != sig["2.19.0"]  # 1 s form is a different extraction geometry
    assert feature_set_descriptor(load_model("classical-emotion-2.14.0"))["signature"] == sig["2.14.0"]


@pytest.mark.parametrize(
    "key",
    ["classical-emotion-2.16.4", "classical-emotion-2.17.0", "classical-emotion-2.17.1", "classical-emotion-2.19.0"],
)
def test_rms_enable_thresholds_tunable(key):
    model = load_model(key)
    defaults = model.get_default_rms_enable_thresholds()
    assert "ANGER" in defaults and defaults["ANGER"] > 0
    current = model.get_rms_enable_thresholds()
    assert current["ANGER"] == defaults["ANGER"]
    model.set_rms_enable_thresholds(ANGER=3.55)
    assert model.get_rms_enable_thresholds()["ANGER"] == pytest.approx(3.55)
    assert model.get_rms_enable_thresholds()["HAPPINESS"] == defaults["HAPPINESS"]
    restored = model.reset_rms_enable_thresholds()
    assert restored["ANGER"] == defaults["ANGER"]
    with pytest.raises(AttributeError):
        load_model("classical-emotion-2.14.0").set_rms_enable_thresholds(ANGER=1.0)


def test_anger_low_maps_to_half_anger_half_neutral():
    from reak_core.femg.emotions import _feature_label, _intensities
    from reak_core.models.base import EmotionWindowResult

    probs = {c: (1.0 if c == "Anger" else 0.0) for c in EMOTION_COLUMNS}
    result = EmotionWindowResult(
        probabilities=probs,
        label="Anger",
        confidence=1.0,
        channel_rms=np.zeros(8),
        model_features=np.zeros(19),
        emitted_label="ANGER-LOW",
    )
    intensities = _intensities(result, one_hot=True)
    assert _feature_label(result) == "ANGER-LOW"
    assert intensities == [0.5 if c in ("Anger", "Neutral") else 0.0 for c in EMOTION_COLUMNS]


@pytest.mark.parametrize(
    ("key", "feature_set", "n_features", "emits_fear"),
    [
        ("classical-emotion-2.7.0", "extended_nm_a_rmsunit", 19, False),
        ("classical-emotion-2.8.0", "extended_nm_a_floor", 27, False),
        ("classical-emotion-2.9.0", "session_neutral_log_rms", 25, True),
        ("classical-emotion-2.10.0", "session_neutral_log_rms", 25, True),
        ("classical-emotion-2.11.0", "extended_nm_a_rmsunit", 19, True),
        ("classical-emotion-2.12.0", "extended_nm_a_rmsunit", 19, True),
        ("classical-emotion-2.13.0", "extended_nm_a_rmsunit", 19, True),
        ("classical-emotion-2.14.0", "extended_nm_a_rmsunit", 19, True),
        ("classical-emotion-2.15.0", "extended_nm_a_rmsunit", 19, True),
        ("classical-emotion-2.16.1", "extended_nm_a_rmsunit", 19, True),
        ("classical-emotion-2.16.3", "extended_nm_a_rmsunit", 19, True),
        ("classical-emotion-2.16.4", "extended_nm_a_rmsunit", 19, True),
        ("classical-emotion-2.17.0", "extended_nm_a_rmsunit", 19, True),
        ("classical-emotion-2.17.1", "extended_nm_a_rmsunit", 19, True),
        ("classical-emotion-2.19.0", "extended_nm_a_rmsunit", 19, True),
    ],
)
def test_outputs_and_schema_for_selectable_releases(session_copy, key, feature_set, n_features, emits_fear):
    root, run = _run(session_copy, "baseline", key)
    assert run.model == key and run.windows == 297 and run.null_windows == 0
    emotions = pd.read_csv(os.path.join(root, "results", "Emotions.csv"), na_values=["NULL"])
    assert list(emotions.columns) == ["Timestamp"] + EMOTION_COLUMNS
    np.testing.assert_allclose(emotions[EMOTION_COLUMNS].dropna().sum(axis=1), 1.0, atol=1e-9)
    inputs = pd.read_csv(os.path.join(root, "features", "emotions", "emotionClassifierInputs.csv"))
    feature_cols = list(inputs.columns[1 : 1 + n_features])
    assert len(feature_cols) == n_features
    assert list(inputs.columns[1 + n_features : 1 + n_features + 2]) == ["PredictedLabel", "PredictedConfidence"]
    assert np.isfinite(inputs.iloc[:, 1 : 1 + n_features].to_numpy()).all()
    anger_low = key.endswith(("2.16.3", "2.16.4"))
    allowed = set(EMOTION_COLUMNS) | ({"ANGER-LOW"} if anger_low else set())
    if emits_fear:
        assert set(inputs["PredictedLabel"]).issubset(allowed)
    else:
        assert (inputs["PredictedLabel"] != "Fear").all()
    with open(os.path.join(root, "results", "emotion_model.json"), encoding="utf-8") as fh:
        sidecar = json.load(fh)
    assert sidecar["model"] == key and sidecar["feature_set"] == feature_set
    assert sidecar["model_name"] == "classical-emotion"
    assert sidecar["kind"] == "classical"


def test_high_rms_heuristic_threshold_is_a_parameter(session_copy):
    # Intensity-product releases (2.19.0+) skip the legacy sum-RMS relabel; use a gated one-hot release.
    key = "classical-emotion-2.17.1"
    _, default = _run(session_copy, "emg_rms_threshold", key)
    _, raised = _run(session_copy, "emg_rms_threshold", key, high_rms_threshold_uv=1000.0)
    _, disabled = _run(session_copy, "emg_rms_threshold", key, high_rms_enabled=False)
    assert default.relabeled_high_rms > 0 and raised.relabeled_high_rms == 0 and disabled.relabeled_high_rms == 0
    _, intensity = _run(session_copy, "emg_rms_threshold", None)
    assert intensity.model == "classical-emotion-2.19.0" and intensity.relabeled_high_rms == 0


def test_avg_rms_holds_labels_after_high_rms_relabel(session_copy):
    root, run = _run(session_copy, "emg_rms_threshold", "classical-emotion-2.14.0")
    features = os.path.join(root, "features", "emotions")
    avg = pd.read_csv(os.path.join(features, "avgRms.csv"))
    raw = pd.read_csv(os.path.join(features, "emotionClassifierInputs.csv"))
    relabeled = pd.read_csv(os.path.join(features, "relabeled-samples.csv"))
    changed = avg.loc[avg["PredictedLabel"] != raw["PredictedLabel"], "Timestamp"]
    assert run.relabeled_high_rms > 0 and len(changed) > 0
    assert set(changed) <= set(relabeled["Timestamp"])


def test_low_confidence_only_for_2_5_0(session_copy):
    _, m25 = _run(session_copy, "baseline", "classical-emotion-2.5.0")
    _, m26 = _run(session_copy, "baseline", "classical-emotion-2.6.0")
    assert m25.relabeled_low_confidence > 0 and m26.relabeled_low_confidence == 0


@pytest.mark.parametrize("case", ["exg_inf_values", "exg_full_scale"])
def test_invalid_samples_void_their_windows(session_copy, case):
    root, run = _run(session_copy, case, None)
    invalid_rows = np.where(invalid_mask(load_exg(root).data).any(axis=1))[0]
    starts = range(0, 37500 - 500 + 1, 125)
    expected = sum(1 for s in starts if ((invalid_rows >= s) & (invalid_rows < s + 500)).any())
    assert expected > 0 and run.null_windows == expected


def test_old_disconnect_value_inside_windows_is_not_invalid(session_copy):
    _, run = _run(session_copy, "exg_single_invalid", None)
    assert run.null_windows == 0  # the case writes 187 500 µV, no longer invalid (D6)


def test_legacy_disconnect_value_is_not_invalid(session_copy):
    _, run = _run(session_copy, "exg_dead_channel", None)
    assert run.null_windows == 0  # 187 500 µV dates from before the gain change (D6)
