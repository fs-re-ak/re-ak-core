"""RMS enable-gate presets and under-gate rewrite helpers (2.16.3+).

Thresholds are inference/config parameters — not part of sklearn fit.
Presets only change the Anger enable floor; other emotions keep the 2.15 sidecar.
"""

from __future__ import annotations

from typing import Any, Callable

# From classical-emotion-2.14.0 / 2.15.0 training Neutral quantiles (mean channel-RMS).
NEUTRAL_Q2_MEAN_RMS = 3.5468935244832465
NEUTRAL_Q3_MEAN_RMS = 4.743484912527945

GATE_PRESETS = ("standard", "sensitive")

# Default under-gate rewrite: Anger → ANGER-LOW; others omit → NEUTRAL.
DEFAULT_UNDER_GATE_LABELS = {"ANGER": "ANGER-LOW"}


def resolve_enable_thresholds(
    base_enable: dict[str, float],
    preset: str = "standard",
) -> dict[str, float]:
    """Copy *base_enable* and set Anger floor from the discrete preset."""
    preset = str(preset or "standard").lower()
    if preset not in GATE_PRESETS:
        raise ValueError(f"unknown rms_enable_preset '{preset}'; choose from {GATE_PRESETS}")
    out = {str(k): float(v) for k, v in dict(base_enable).items()}
    if preset == "sensitive":
        out["ANGER"] = float(NEUTRAL_Q2_MEAN_RMS)
    else:
        out["ANGER"] = float(NEUTRAL_Q3_MEAN_RMS)
    return out


def apply_rms_enable_label(
    pred: str,
    mean_rms: float,
    enable: dict[str, float],
    *,
    under_gate_labels: dict[str, str] | None = None,
    public_label_fn: Callable[[str], str] | None = None,
) -> str:
    """Apply enable gate; under-threshold Anger may become ANGER-LOW."""
    if public_label_fn is None:
        from exg_emotion.analysis.error_audit import public_label as public_label_fn

    pub = public_label_fn(pred)
    if pub == "NEUTRAL":
        return "NEUTRAL"
    if pub == "ANGER-LOW":
        return "ANGER-LOW"
    thr = enable.get(pub)
    if thr is None or mean_rms >= float(thr):
        return pub
    mapping = under_gate_labels if under_gate_labels is not None else DEFAULT_UNDER_GATE_LABELS
    return str(mapping.get(pub, "NEUTRAL"))


def for_auto_neutral_membership(label: str) -> str:
    """Map ANGER-LOW → NEUTRAL so Auto's Neutral set matches 2.16.1."""
    return "NEUTRAL" if str(label).upper() == "ANGER-LOW" else str(label)


def preset_meta(preset: str = "standard") -> dict[str, Any]:
    preset = str(preset or "standard").lower()
    anger_thr = (
        float(NEUTRAL_Q2_MEAN_RMS) if preset == "sensitive" else float(NEUTRAL_Q3_MEAN_RMS)
    )
    return {
        "rms_enable_preset": preset,
        "anger_enable_mean_rms": anger_thr,
        "neutral_q2_mean_rms": float(NEUTRAL_Q2_MEAN_RMS),
        "neutral_q3_mean_rms": float(NEUTRAL_Q3_MEAN_RMS),
        "under_gate_labels": dict(DEFAULT_UNDER_GATE_LABELS),
    }


def anger_low_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    """Precision/recall of ANGER-LOW vs true Anger; split of true Anger outcomes."""
    from exg_emotion.analysis.error_audit import public_label

    true8 = [public_label(t) for t in y_true]
    pred_raw = [str(p) for p in y_pred]
    n_true_anger = sum(1 for t in true8 if t == "ANGER")
    n_pred_low = sum(1 for p in pred_raw if p == "ANGER-LOW")
    n_pred_anger = sum(1 for p in pred_raw if public_label(p) == "ANGER" and p != "ANGER-LOW")
    n_low_correct = sum(
        1 for t, p in zip(true8, pred_raw) if p == "ANGER-LOW" and t == "ANGER"
    )
    n_true_to_anger = sum(
        1
        for t, p in zip(true8, pred_raw)
        if t == "ANGER" and public_label(p) == "ANGER" and p != "ANGER-LOW"
    )
    n_true_to_low = sum(1 for t, p in zip(true8, pred_raw) if t == "ANGER" and p == "ANGER-LOW")
    n_true_to_other = n_true_anger - n_true_to_anger - n_true_to_low
    return {
        "n_true_anger": int(n_true_anger),
        "n_pred_anger": int(n_pred_anger),
        "n_pred_anger_low": int(n_pred_low),
        "anger_low_precision_vs_anger": (
            float(n_low_correct / n_pred_low) if n_pred_low else None
        ),
        "anger_low_recall_of_anger": (
            float(n_true_to_low / n_true_anger) if n_true_anger else None
        ),
        "true_anger_to_anger": int(n_true_to_anger),
        "true_anger_to_anger_low": int(n_true_to_low),
        "true_anger_to_other": int(n_true_to_other),
        "combined_anger_recall": (
            float((n_true_to_anger + n_true_to_low) / n_true_anger) if n_true_anger else None
        ),
    }
