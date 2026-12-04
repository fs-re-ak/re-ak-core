# classical-emotion v2.16.4 — Integration guide

**Same as 2.16.3** (classifier = 2.16.1 weights, Neutral Auto `max_iters=1`,
under-gate Anger → **`ANGER-LOW`**, standard enable floors). **New:** RMS
enable gates are **tunable at runtime** via the Predictor API — no refit.

## Tunable RMS enable gates

Defaults match 2.16.3 / 2.15 (Anger+Contempt @ Neutral Q3 ≈ 4.74; other
emotions @ training Q1). Integrators may raise/lower any emotion’s floor on
the fly:

```python
pred = Predictor.from_release_dir(release)

# Inspect
print(pred.get_rms_enable_thresholds())
print(pred.get_default_rms_enable_thresholds())

# More sensitive Anger (lower floor), keep others
pred.set_rms_enable_thresholds(ANGER=3.55)

# Or pass a dict (merge=True by default)
pred.set_rms_enable_thresholds({"HAPPINESS": 8.0, "SADNESS": 6.5})

# Replace the whole map
pred.set_rms_enable_thresholds({"ANGER": 3.55, "CONTEMPT": 4.74}, merge=False)

# Back to package defaults
pred.reset_rms_enable_thresholds()
```

| API | Role |
|---|---|
| `get_rms_enable_thresholds()` | Active floors (µV mean channel-RMS) |
| `get_default_rms_enable_thresholds()` | Shipped defaults |
| `set_rms_enable_thresholds(...)` | Override one or more emotions |
| `reset_rms_enable_thresholds()` | Restore shipped defaults |
| `get/set/reset_rms_under_gate_labels()` | What to emit under the floor (default `ANGER→ANGER-LOW`) |

Lower floor → **more sensitive** for that emotion. `NEUTRAL` is never gated.
Do not set a key named `ANGER-LOW` (emission label only — tune `ANGER`).

## ANGER-LOW

Unchanged from 2.16.3: when the classifier predicts Anger and mean RMS is
below the **current** Anger enable floor, emit **`ANGER-LOW`**
(`low_confidence=True`). Collapse to **ANGER** for 8-way accuracy; keep
separate for quiet-Anger segmentation. See `anger_low.json`.

## Recording Auto

Call **`set_subject_context(windows)` once per recording** before `predict`
(same as 2.16.1 / 2.16.3).

| | |
|---|---|
| Feature set | `extended_nm_a_rmsunit` (19 features) |
| Classifier | identical to 2.16.3 / 2.16.1 / 2.15.0 |
| Runtime gate | per-emotion floors (defaults = 2.16.3); **tunable via API** |
| Under-gate Anger | **`ANGER-LOW`** |
| Recording calib | Neutral power Auto (`max_iters=1`) |
| Fear | **emitted** when enabled by RMS |
| Train exclusion | P004, P007, P008, P009, P013, P018 |
| Do **not** apply | NLMS; gated-prior calibration |

Copy this **entire directory** (or unzip `classical-emotion-2.16.4.zip`).

The production alias points to **classical-emotion:2.16.4**.

---

## Pipeline position

```
raw 8-ch EXG
    → 60 Hz notch, then 20–110 Hz bandpass
    → 2.0 s windows (500 samples at 250 Hz)
    → set_subject_context(all recording windows)   # once
    → optional: set_rms_enable_thresholds(...)     # sensitivity
    → this model (EQ + classifier + RMS gate)
```

---

## Minimal integration

```python
import sys
from pathlib import Path
import numpy as np

release = Path("path/to/classical-emotion/2.16.4")
sys.path.insert(0, str(release))
from exg_emotion.runtime.predictor import Predictor

pred = Predictor.from_release_dir(release)
pred.set_subject_context(windows)
# optional sensitivity tweak for this run / session:
# pred.set_rms_enable_thresholds(ANGER=3.55)
out = pred.predict(window)
label_8 = "ANGER" if out.label == "ANGER-LOW" else out.label
```
