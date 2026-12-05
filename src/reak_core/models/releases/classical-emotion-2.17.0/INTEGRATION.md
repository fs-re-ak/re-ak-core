# classical-emotion v2.17.0 — Integration guide

**19-D `extended_nm_a_rmsunit`** (same features as 2.14.0 / 2.7.0). No session
calibration in this package. FEAR is **emitted**.

Training discards the same recordings as 2.14.0
(P004, P007, P008, P009, P013, P018). Sample rule on HOLD windows after
disconnect / coverage / rail gates (Q3 from included NEUTRAL):

- **All NEUTRAL** kept
- **All ANGER** kept (no Neutral-Q2 floor — change vs 2.14.0)
- **All CONTEMPT** kept (no Neutral-Q3 floor — change vs 2.14.0)
- **Other non-NEUTRAL** kept if mean channel RMS ≥ Neutral **Q3**

FS002_S02–S07 and MB001 are included.

| | |
|---|---|
| Feature set | `extended_nm_a_rmsunit` (19 features) |
| Sample rule | keep Anger+Contempt+Neutral; other ≥ Neutral Q3 |
| Fear | **emitted** |
| Train exclusion | P004, P007, P008, P009, P013, P018 |
| Do **not** apply | NLMS; gated-prior `set_subject_context` |

Copy this **entire directory** (or unzip `classical-emotion-2.17.0.zip`).

Production alias is **not** retargeted by this release.

---

## Minimal integration

```python
import sys
from pathlib import Path

release = Path("path/to/classical-emotion/2.17.0")
sys.path.insert(0, str(release))
from exg_emotion.runtime.predictor import Predictor

pred = Predictor.from_release_dir(release)
out = pred.predict(window)  # [8, 500]
```
