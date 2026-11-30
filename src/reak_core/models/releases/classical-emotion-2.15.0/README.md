# classical-emotion v2.15.0 — Integration guide

**Same classifier as 2.14.0** (19-D `extended_nm_a_rmsunit`, FEAR emitted,
same train exclusions and sample floors). **New at inference:** an RMS
enable gate.

## Enable rule

After the sklearn argmax (and contempt merge):

| Predicted label | Emitted only if mean channel-RMS ≥ |
|---|---|
| NEUTRAL | always |
| ANGER, CONTEMPT | Neutral **Q3** (from 2.14 training neutrals) |
| HAPPINESS, DISGUST, FEAR, SURPRISE, SADNESS | that emotion's training **Q1** |

If the predicted emotion is below its enable floor, the emitted label is
**NEUTRAL** (`low_confidence=True`, reason explains the rewrite).

Thresholds are in `rms_enable_thresholds.json` (and embedded in `config.json`).

| | |
|---|---|
| Feature set | `extended_nm_a_rmsunit` (19 features) |
| Classifier | identical to 2.14.0 |
| Runtime gate | emotion Q1 / Anger+Contempt @ Neutral Q3 |
| Fear | **emitted** when enabled by RMS |
| Train exclusion | P004, P007, P008, P009, P013, P018 |
| Do **not** apply | NLMS; gated-prior `set_subject_context` |

Copy this **entire directory** (or unzip `classical-emotion-2.15.0.zip`).

The production alias stays **classical-emotion:2.6.0**.

---

## Pipeline position

```
raw 8-ch EXG
    → 60 Hz notch, then 20–110 Hz bandpass
    → 2.0 s windows (500 samples at 250 Hz)
    → this model (classifier + RMS enable gate)
```

Do not run NLMS. Do not call `set_subject_context`.

---

## Minimal integration

```python
import sys
from pathlib import Path
import numpy as np

release = Path("path/to/classical-emotion/2.15.0")
sys.path.insert(0, str(release))
from exg_emotion.runtime.predictor import Predictor

pred = Predictor.from_release_dir(release)
out = pred.predict(window)  # [8, 500]
print(out.label, out.probabilities[out.label], out.reason)
```

FEAR may be the predicted label when mean RMS reaches the FEAR enable floor.
Output is 8-way after contempt merge.
