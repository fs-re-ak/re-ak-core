# classical-emotion v2.19.0 — Integration guide

**Dual window forms** (see repo `docs/DECISIONS.md`):

| Form | Window | Checkpoint | Load |
|---|---|---|---|
| **normal** (default) | 2.0 s / 500 samples | `pipeline.joblib` | `Predictor.from_release_dir(path)` |
| **short** | 1.0 s / 250 samples | `pipeline_short.joblib` | `Predictor.from_release_dir(path, variant="short")` |

**Train vs operate:** train = non-overlapping; operate = **0.5 overlap** (normal hop 1.0 s; short hop 0.5 s).

Train recipe: **2.17.0 HERMES** + **unprocessed Malefycia terrain** (no Neutral Auto EQ at train).
Normal uses 2 s `features.csv`; short uses 1 s `features_1s.csv`. Domain weights HERMES 1/3 · terrain 2/3, class-balanced within domain. Train floor: NEUTRAL keep; ANGER/CONTEMPT ≥ Neutral Q2; others ≥ Q3.

Production alias: **`classical-emotion:2.19.0`**.

Also see the short checklist: [`docs/classical_emotion_2190_outputs.md`](classical_emotion_2190_outputs.md).

Copy this **entire directory** (or unzip `classical-emotion-2.19.0.zip`).

---

## 1. Normal and short models

```python
import sys
from pathlib import Path
import numpy as np

release = Path("path/to/classical-emotion/2.19.0")
sys.path.insert(0, str(release))
from exg_emotion.runtime.predictor import Predictor

# Normal — 2.0 s windows, shape [n, 8, 500] or [8, 500]
pred = Predictor.from_release_dir(release)
pred.set_subject_context(windows_2s)   # once per recording
out = pred.predict(window_2s)          # EmotionPrediction

# Short — 1.0 s windows, shape [n, 8, 250] or [8, 250]
pred_s = Predictor.from_release_dir(release, variant="short")
pred_s.set_subject_context(windows_1s)
out_s = pred_s.predict(window_1s)
```

Both share the same Neutral Auto reference and the same RMS enable-gate table.

| | |
|---|---|
| Feature set | `extended_nm_a_rmsunit` (19 features) |
| Recording calib | Neutral power Auto (`max_iters=1`) via `set_subject_context` |
| Fear | emitted when above its RMS floor |
| Do **not** apply | NLMS; gated-prior calibration |

---

## 2. Neutral Auto (recording baseline)

**Full replication spec:** [`neutral_power_auto.md`](NEUTRAL_AUTO.md)
(shipped in the release as `NEUTRAL_AUTO.md`). Algorithm `rms_baseline_auto_v1`.
Summary for agents:

1. Call **`set_subject_context(windows)` once** per recording with all filtered
   windows `[N, 8, T]` (`T=500` or `250`). This fits and stores per-channel
   power offsets; every later `predict` applies them before features.
2. **Reference:** `eq_reference_neutral.json` → per-channel Neutral power
   `P_ref[c] = channel_rms_median[c]²` (µV²).
3. **Score** all windows with the classifier **without** stored offsets.
   RMS enable gate still runs. Treat `ANGER-LOW` as Neutral for membership only.
4. If no Neutral → fail, offsets = 0.
5. For each iteration (`max_iters=1` in 2.19.0):
   - `P_user[c] = median(rms_raw[neu, c]²)` over current Neutral indices  
     (**always from the first-pass raw RMS**, not the EQ’d RMS)
   - `o[c] = P_ref[c] - P_user[c]` (`offset_mode="any"`; may be negative)
   - EQ all windows: `target_P = max(P + o, 1e-12)`, scale samples by
     `sqrt(target_P)/rms`, re-classify
6. Keep final `o`. Subsequent `predict(w)`: apply the same EQ, then features →
   classifier → RMS enable gate.

Config block (`config.json`):

```json
"neutral_power_auto": {
  "enabled": true,
  "max_iters": 1,
  "offset_mode": "any",
  "algorithm_version": "rms_baseline_auto_v1",
  "neutral_source": "predicted",
  "ref_file": "eq_reference_neutral.json"
}
```

---

## 3. Per-emotion RMS gating

After Neutral Auto + classifier, each non-Neutral call is checked against an
**enable floor** on `rms_mean` (µV). If `rms_mean < floor(label)` → remapped to
**NEUTRAL**. Neutral itself is never gated (`floor=0`).

Policy: emotion **Q1** of train-pool `rms_mean`, except **ANGER** and **CONTEMPT**
use **HERMES Neutral Q3**. Values live in `rms_enable_thresholds.json`
(`enable_min_mean_rms`):

| Emotion | Enable min `rms_mean` |
|---|---|
| NEUTRAL | 0 |
| ANGER | ≈ 4.74 (Neutral Q3) |
| CONTEMPT | ≈ 4.74 (Neutral Q3) |
| SURPRISE | ≈ 11.96 (class Q1) |
| HAPPINESS | ≈ 12.71 |
| DISGUST | ≈ 13.60 |
| SADNESS | ≈ 14.53 |
| FEAR | ≈ 16.45 |

```python
pred.get_rms_enable_thresholds()
pred.set_rms_enable_thresholds(ANGER=3.55)  # more sensitive
pred.set_rms_enable_thresholds(ANGER=6.0)   # stricter
pred.reset_rms_enable_thresholds()
```

**Ungated** = classifier label after Neutral Auto, **before** this RMS remap.
Field caches store both (`lab_pregate_*` / `lab_enable_*`).

---

## 4. One-hot output

Runtime prediction is a **single label** (`out.label`) plus optional
`out.probabilities`. For timeline / morph products, expand to one-hot on the
0.5 s production grid (same shape as `Emotions.csv`):

| Timestamp | Neutral | Happiness | Anger | … |
|---|---|---|---|---|
| t | 1 | 0 | 0 | … |
| t+0.5 | 0 | 1 | 0 | … |

Rules:

1. Run Predictor (normal or short) with Auto + gates as needed.
2. Map each grid stamp to the nearest classifier window.
3. Winner column = **1**, others = **0**. Keep original `NULL` rows as null.

That is the classical one-hot product (shares sum to 1 per labeled row).

---

## 5. Intensity output (“one-hot intensity”)

Intensity is a **post-process** on top of labels (not a second classifier).

**Important:** the intensity path uses **ungated** labels — Neutral Auto +
classifier only — **not** the per-emotion RMS enable gate. Weak emotion calls
stay as that emotion (then get a low `I`); they are **not** remapped to Neutral
by `enable_min_mean_rms`. (RMS gating remains available for the classical
one-hot / production path.)

Train-pool empirical CDFs of `rms_mean` ship as:

- `intensity_rms_cdf.npz` — sorted `rms_<EMOTION>` arrays  
- `intensity_rms_cdf_meta.json` — policy + class quantiles  

### Per-window intensity

For a filled label `E` and window `rms_mean`:

- Non-Neutral: `I = F_E(rms)` ∈ [0, 1] (empirical CDF, clamp).
- Reference only (feature sidecar): `neutral_intensity_inverted = 1 − F_Neutral(rms)`.

### Artefact fill (recommended for field / morph)

Start from **ungated** labels. Mark artefact if `rms_mean ≥ 100` **or** mean
MDF `< 35.5` Hz. Replace with nearest **clean** label within **3.05 s**, else
**Neutral**. Then compute `I` for the **filled** label.

### Emotions.csv intensity columns

Same 8 emotion columns as one-hot, but:

| Case | Row |
|---|---|
| Label = Neutral | `Neutral = 1`, others `0` |
| Label = emotion E with intensity I | `E = I`, `Neutral = 1 − I`, others `0` |

Labeled rows always sum to **1**. Track full detail (ungated label, artefact flag,
filled label, `rms_mean`, `mdf_moy`, `intensity`, `neutral_intensity_inverted`) in a
sidecar (e.g. `features/emotions/…` or `results/data/ce2190_intensity/windows/`).

### Batch helpers (this repo)

```text
scripts/export_field_emotions_2190_intensity.py   # KIWI / MCQ / Malefycia → Emotions_2190_intensity.csv
scripts/export_malefycia_emotions_2190_intensity.py
# Malefycia morph / pies live under 2026-10-Malefycia (morph_timeline_2190_intensity.py, …)
```

---

## Pipeline position

```
raw 8-ch EXG
  → 60 Hz notch, 20–110 Hz bandpass
  → windows: 2.0 s (normal) or 1.0 s (short); operate @ 0.5 overlap
  → set_subject_context(all windows) once
  → optional set_rms_enable_thresholds(...)
  → Predictor → label (+ probabilities)
       ├─ + RMS enable gate → one-hot Emotions.csv (winner = 1)
       └─ intensity path (ungated; no RMS enable gate):
            artefact fill → I = F_E(rms)
            → Emotions intensity (E=I, Neutral=1−I)
```

---

## Minimal smoke

```python
pred = Predictor.from_release_dir(release)
pred.set_subject_context(windows_2s)
print(pred.predict(windows_2s[0]).label)

pred_s = Predictor.from_release_dir(release, variant="short")
pred_s.set_subject_context(windows_1s)
print(pred_s.predict(windows_1s[0]).label)
print(pred.get_rms_enable_thresholds()["FEAR"])
```
