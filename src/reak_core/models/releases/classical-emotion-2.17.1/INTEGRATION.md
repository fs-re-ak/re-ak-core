# classical-emotion v2.17.1 — Integration guide

**Dual window forms** in one release (convention for classical-emotion going
forward):

| Form | Window | Checkpoint | Load |
|---|---|---|---|
| **normal** (default) | 2.0 s / 500 samples | `pipeline.joblib` | `Predictor.from_release_dir(path)` |
| **short** | 1.0 s / 250 samples | `pipeline_short.joblib` | `Predictor.from_release_dir(path, variant="short")` |

Both use the same strategy: 2.17.0 pool + **FS004 ANGER_LOW→ANGER**, plus
**2.16.1 runtime** (Neutral Auto `max_iters=1` + tunable RMS enable gate;
under-threshold → **Neutral**).

## Tunable RMS enable gates

Defaults match **2.16.1** (Anger+Contempt @ Neutral Q3 ≈ 4.74). Shared by both
forms:

```python
pred = Predictor.from_release_dir(release)                 # 2 s
pred_s = Predictor.from_release_dir(release, variant="short")  # 1 s
pred.set_rms_enable_thresholds(ANGER=3.55)   # more sensitive
pred.set_rms_enable_thresholds(ANGER=6.0)    # gate more low frown → Neutral
pred.reset_rms_enable_thresholds()
```

## Recording Auto

Call **`set_subject_context(windows)` once per recording** before `predict`.
Pass windows matching the loaded form (`[n, 8, 500]` or `[n, 8, 250]`).

| | |
|---|---|
| Feature set | `extended_nm_a_rmsunit` (19 features) |
| Classifier | **2.17.1** normal + short |
| Runtime gate | 2.16.1 defaults; **tunable**; below → **Neutral** |
| Recording calib | Neutral power Auto (`max_iters=1`) |
| Fear | **emitted** when enabled by RMS |
| Train exclusion | P004, P007, P008, P009, P013, P018 |
| Do **not** apply | NLMS; gated-prior calibration |

Copy this **entire directory** (or unzip `classical-emotion-2.17.1.zip`).

Production alias: **classical-emotion:2.17.1**.

---

## Pipeline position

```
raw 8-ch EXG
    → 60 Hz notch, then 20–110 Hz bandpass
    → windows: 2.0 s (normal) or 1.0 s non-overlapping (short)
    → set_subject_context(all recording windows)   # once
    → optional: set_rms_enable_thresholds(...)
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

pred = Predictor.from_release_dir(release)  # normal 2 s
pred.set_subject_context(windows_2s)
out = pred.predict(window_2s)

pred_s = Predictor.from_release_dir(release, variant="short")
pred_s.set_subject_context(windows_1s)
out_s = pred_s.predict(window_1s)
```
