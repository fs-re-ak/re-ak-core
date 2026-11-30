# classical-emotion v2.16.1 — Integration guide

**Same classifier + RMS enable gate as 2.15.0** (19-D `extended_nm_a_rmsunit`).
**New at recording start:** Neutral power-offset Auto (`max_iters=1`).

## Field Neutral-gain notice

On **209** unlabeled field sessions vs **2.15.0**, **75** sessions had
Neutral ≤ 30%. Among those, Neutral rose by **≥10 percentage points** after
recording-level Neutral Auto (`max_iters=1`):

| Metric | Value |
|---|---|
| Sessions with Neutral ≤30% on 2.15 | 75 / 209 (35.9%) |
| Of those, Neutral +≥10 pp | **38 / 75 (50.7%)** |
| All sessions with Neutral +≥10 pp | 80 / 209 (38.3%) |
| Mean / median gain (hit subset) | +17.1 / +16.2 pp |

Most of the ≥10 pp gains were in **2026-10-Malefycia**. For comparison on the
same ≤30% cohort: 2.16.0 (5 iters) = 43/75 (57%); 2.16.2 (boost-only) = 0/75.

LOSO included-subject mean accuracy ≈ **52.2%** (n=25); production alias
unchanged.

## Recording Auto

Call **`set_subject_context(windows)` once per recording** before
`predict`. The model:

1. Classifies the provided windows with the 2.15 gate (no offsets yet)
2. Takes the **predicted Neutral** set’s median channel power
3. Sets per-channel offsets `o = P_ref − P_user` (µV²)
4. Stores offsets; every later `predict` applies power-domain EQ then the
   RMS enable gate

Reference Neutral power is `eq_reference_neutral.json` (lab Neutral medians
from the 2.14/2.15 train recipe). Algorithm: `rms_baseline_auto_v1`,
`offset_mode=any`, `max_iters=1`.

| | |
|---|---|
| Feature set | `extended_nm_a_rmsunit` (19 features) |
| Classifier | identical to 2.15.0 / 2.14.0 |
| Runtime gate | emotion Q1 / Anger+Contempt @ Neutral Q3 |
| Recording calib | Neutral power Auto (`max_iters=1`) |
| Fear | **emitted** when enabled by RMS |
| Train exclusion | P004, P007, P008, P009, P013, P018 |
| Do **not** apply | NLMS; gated-prior calibration |

Copy this **entire directory** (or unzip `classical-emotion-2.16.1.zip`).

The production alias stays **classical-emotion:2.6.0**.

---

## Pipeline position

```
raw 8-ch EXG
    → 60 Hz notch, then 20–110 Hz bandpass
    → 2.0 s windows (500 samples at 250 Hz)
    → set_subject_context(all recording windows)   # once
    → this model (EQ offsets + classifier + RMS enable gate)
```

Do not run NLMS. Do call `set_subject_context` once per recording.

---

## Minimal integration

```python
import sys
from pathlib import Path
import numpy as np

release = Path("path/to/classical-emotion/2.16.1")
sys.path.insert(0, str(release))
from exg_emotion.runtime.predictor import Predictor

pred = Predictor.from_release_dir(release)
# windows: [n_windows, 8, 500] for this recording
pred.set_subject_context(windows)
print(pred.last_calibration)  # offsets, iters, Neutral counts

out = pred.predict(window)  # [8, 500]
print(out.label, out.probabilities[out.label], out.reason)
```

Without `set_subject_context`, behaviour matches 2.15.0 (no power EQ).
Output is 8-way after contempt merge.
