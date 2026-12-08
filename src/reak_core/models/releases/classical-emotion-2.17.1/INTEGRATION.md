# classical-emotion v2.17.1 — Integration guide

**2.16.1 runtime** (Neutral Auto `max_iters=1` + RMS enable gate) on a
classifier trained like **2.17.0** plus **FS004 ANGER_LOW** windows labeled
**ANGER** (low-amplitude frown in the Anger class). The enable gate is the
field knob: raise the Anger floor to treat borderline low frown as Neutral;
lower it to emit Anger.

## Tunable RMS enable gates

Defaults match **2.16.1 / 2.17.0** (Anger+Contempt @ Neutral Q3 ≈ 4.74; other
emotions @ training Q1). Below floor → **Neutral**.

```python
pred = Predictor.from_release_dir(release)
pred.set_rms_enable_thresholds(ANGER=3.55)   # more sensitive
pred.set_rms_enable_thresholds(ANGER=6.0)    # gate more low frown → Neutral
pred.reset_rms_enable_thresholds()
```

| API | Role |
|---|---|
| `get_rms_enable_thresholds()` | Active floors (µV mean channel-RMS) |
| `get_default_rms_enable_thresholds()` | Shipped defaults |
| `set_rms_enable_thresholds(...)` | Override one or more emotions |
| `reset_rms_enable_thresholds()` | Restore shipped defaults |

## Recording Auto

Call **`set_subject_context(windows)` once per recording** before `predict`
(same as 2.16.1 / 2.17.0).

| | |
|---|---|
| Feature set | `extended_nm_a_rmsunit` (19 features) |
| Classifier | **2.17.1** (2.17.0 + FS004 ANGER_LOW→ANGER) |
| Runtime gate | 2.16.1 defaults; **tunable**; below → **Neutral** |
| Recording calib | Neutral power Auto (`max_iters=1`) |
| Fear | **emitted** when enabled by RMS |
| Train exclusion | P004, P007, P008, P009, P013, P018 |
| Do **not** apply | NLMS; gated-prior calibration |

Copy this **entire directory** (or unzip `classical-emotion-2.17.1.zip`).

The production alias points to **classical-emotion:2.17.1**.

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

release = Path("path/to/classical-emotion/2.17.1")
sys.path.insert(0, str(release))
from exg_emotion.runtime.predictor import Predictor

pred = Predictor.from_release_dir(release)
pred.set_subject_context(windows)
# optional: pred.set_rms_enable_thresholds(ANGER=3.55)
out = pred.predict(window)
```

Without `set_subject_context`, behaviour matches gate-only (no power EQ).
