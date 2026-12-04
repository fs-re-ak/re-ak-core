# classical-emotion v2.16.3 — Integration guide

**Same as 2.16.1** (19-D `extended_nm_a_rmsunit`, RMS enable gate, Neutral
Auto `max_iters=1`), with one emission change: under-gate **Anger** is logged
as **`ANGER-LOW`** instead of Neutral.

## ANGER-LOW

`ANGER-LOW` is a **runtime emission label**, not a trained class. The
logistic regression still predicts among the usual 9 training labels; after
contempt merge the public head is 8-way plus this optional gate rewrite.

| | |
|---|---|
| When emitted | Classifier public label is **ANGER** and mean channel-RMS is **below** the Anger enable floor |
| Enable floor (this release) | Neutral **Q3** ≈ **4.74** µV (`rms_enable_preset=standard`, same as 2.16.1) |
| Above the floor | Emitted label stays **`ANGER`** |
| Other under-gate emotions | Still rewritten to **`NEUTRAL`** (unchanged) |
| `low_confidence` | **True** when `ANGER-LOW` is emitted; `reason` explains the gate |
| 8-way / accuracy collapse | Treat **`ANGER-LOW` as `ANGER`** (same emotion for scoring) |
| Segmentation | Keep the raw string `ANGER-LOW` when you need “quiet Anger” vs full Anger |

Typical use: dashboards that collapse to 8 emotions map `ANGER-LOW` → `Anger`;
analytics that care about amplitude keep the two labels separate.

Probabilities on an `ANGER-LOW` prediction are still the underlying classifier
distribution (Anger was the argmax before the gate rewrite).

## Recording Auto

Call **`set_subject_context(windows)` once per recording** before `predict`
(same as 2.16.1). During Auto, `ANGER-LOW` is treated as Neutral for Neutral-set
membership so calibration matches 2.16.1; final `predict` still emits
`ANGER-LOW` when the gate applies.

| | |
|---|---|
| Feature set | `extended_nm_a_rmsunit` (19 features) |
| Classifier | identical to 2.16.1 / 2.15.0 / 2.14.0 |
| Runtime gate | emotion Q1; Anger+Contempt enable @ Neutral Q3; **Anger under → ANGER-LOW** |
| Gate preset | **standard** (sensitive / Q2 not shipped in this package) |
| Recording calib | Neutral power Auto (`max_iters=1`) |
| Fear | **emitted** when enabled by RMS |
| Train exclusion | P004, P007, P008, P009, P013, P018 |
| Do **not** apply | NLMS; gated-prior calibration |

Copy this **entire directory** (or unzip `classical-emotion-2.16.3.zip`).

The production alias points to **classical-emotion:2.16.3**.

---

## Pipeline position

```
raw 8-ch EXG
    → 60 Hz notch, then 20–110 Hz bandpass
    → 2.0 s windows (500 samples at 250 Hz)
    → set_subject_context(all recording windows)   # once
    → this model (EQ + classifier + RMS gate → may emit ANGER-LOW)
```

Do not run NLMS. Do call `set_subject_context` once per recording.

---

## Minimal integration

```python
import sys
from pathlib import Path
import numpy as np

release = Path("path/to/classical-emotion/2.16.3")
sys.path.insert(0, str(release))
from exg_emotion.runtime.predictor import Predictor

pred = Predictor.from_release_dir(release)
pred.set_subject_context(windows)  # [n_windows, 8, 500]
out = pred.predict(window)         # [8, 500]
print(out.label, out.low_confidence, out.reason)

# 8-way collapse for metrics / UI
label_8 = "ANGER" if out.label == "ANGER-LOW" else out.label
```

Without `set_subject_context`, behaviour matches 2.15.0 gate math except
under-gate Anger → `ANGER-LOW` instead of Neutral.
