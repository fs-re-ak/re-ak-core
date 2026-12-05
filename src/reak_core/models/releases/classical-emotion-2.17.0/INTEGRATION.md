# classical-emotion v2.17.0 — Integration guide

**2.16.1 runtime** (Neutral Auto `max_iters=1` + RMS enable gate) on a **new
classifier** trained with **all Anger and Contempt** windows kept (low-energy
samples included). Other non-NEUTRAL still use the 2.14 / 2.16.1 train floor
(mean RMS ≥ Neutral Q3). Under-threshold predictions emit **Neutral** (not
ANGER-LOW). Enable floors are **tunable at runtime**.

## Tunable RMS enable gates

Defaults match **2.16.1 / 2.15** (Anger+Contempt @ Neutral Q3 ≈ 4.74; other
emotions @ training Q1). If mean channel-RMS is **below** the floor for the
predicted emotion, the emitted label is **Neutral**. Integrators may
raise/lower any emotion’s floor without refitting:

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

Lower floor → **more sensitive** for that emotion. `NEUTRAL` is never gated.
Under-threshold rewrite is always **Neutral** in this release.

Default enable floors (mean channel-RMS, µV):

| Emotion | Default floor |
|---|---|
| NEUTRAL | 0 (never gated) |
| ANGER, CONTEMPT | Neutral Q3 ≈ 4.74 |
| HAPPINESS, DISGUST, FEAR, SURPRISE, SADNESS | that emotion’s training Q1 |

## Recording Auto

Call **`set_subject_context(windows)` once per recording** before `predict`
(same as 2.16.1):

1. Classifies the provided windows with the enable gate (no offsets yet)
2. Takes the **predicted Neutral** set’s median channel power
3. Sets per-channel offsets `o = P_ref − P_user` (µV²)
4. Stores offsets; every later `predict` applies power-domain EQ then the
   RMS enable gate

Reference: `eq_reference_neutral.json`. Algorithm: `rms_baseline_auto_v1`,
`offset_mode=any`, `max_iters=1`.

| | |
|---|---|
| Feature set | `extended_nm_a_rmsunit` (19 features) |
| Classifier | **2.17.0** (Anger+Contempt fully kept at train) |
| Runtime gate | 2.16.1 defaults; **tunable**; below → **Neutral** |
| Recording calib | Neutral power Auto (`max_iters=1`) |
| Fear | **emitted** when enabled by RMS |
| Train exclusion | P004, P007, P008, P009, P013, P018 |
| Do **not** apply | NLMS; gated-prior calibration |

Copy this **entire directory** (or unzip `classical-emotion-2.17.0.zip`).

The production alias points to **classical-emotion:2.17.0**.

---

## Pipeline position

```
raw 8-ch EXG
    → 60 Hz notch, then 20–110 Hz bandpass
    → 2.0 s windows (500 samples at 250 Hz)
    → set_subject_context(all recording windows)   # once
    → optional: set_rms_enable_thresholds(...)     # field sensitivity
    → this model (EQ + classifier + RMS gate → Neutral)
```

---

## Minimal integration

```python
import sys
from pathlib import Path

release = Path("path/to/classical-emotion/2.17.0")
sys.path.insert(0, str(release))
from exg_emotion.runtime.predictor import Predictor

pred = Predictor.from_release_dir(release)
pred.set_subject_context(windows)
# optional: pred.set_rms_enable_thresholds(ANGER=3.55)
out = pred.predict(window)
```

Without `set_subject_context`, behaviour matches gate-only (no power EQ).
