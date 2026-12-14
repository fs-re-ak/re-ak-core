# Neutral power Auto (`rms_baseline_auto_v1`) — replication spec

Recording-level **power-domain** baseline used by classical-emotion **2.16.1+**
(including **2.19.0**). Goal: align the session’s predicted-Neutral channel powers
to the lab Neutral reference, then keep those offsets for every `predict`.

Implementation: `exg_emotion/models/classical_v1/neutral_power_auto.py`  
Hook: `ClassicalEmotionModel.set_subject_context` → `_set_neutral_power_auto_context`  
2.19.0 config: `neutral_power_auto.max_iters=1`, `offset_mode="any"`.

---

## Inputs

| Item | Detail |
|---|---|
| Windows | Filtered EXG, shape `[N, 8, T]` (`T=500` normal / `250` short). Same preprocess as inference (60 Hz notch, 20–110 Hz bandpass). |
| Reference | `eq_reference_neutral.json` in the release: per-channel Neutral **power** medians (µV²). If only `channel_rms_median` is present, use `P_ref = rms_median²`. |
| Classifier | Same pipeline as production `predict` (features + LR). During Auto, **EQ offsets are cleared** so the only EQ is the temporary one inside the Auto loop. |
| RMS enable gate | Still applied inside `predict` during Auto scoring. 2.19.0: under-threshold → **NEUTRAL** (`rms_under_gate_labels: {}`). |

Channels (order fixed):

```
Supraorbital_L, Supraorbital_R, Zygomatic_L, Zygomatic_R,
Temporal_EEG, Glabella, Temporal_R, Nasolabial
```

---

## Power / EQ math

Per channel `c`, for one window with samples `x_c[t]`:

```
rms_c = sqrt(mean(x_c²))
P_c   = rms_c²
```

**Apply offsets** (gains fixed at 0 dB in Auto):

```
target_P_c = max(P_c + o_c, 1e-12)
scale_c    = sqrt(target_P_c) / max(rms_c, 1e-12)
x'_c       = x_c * scale_c
```

Vector form in code: `apply_eq(windows, gains_db=0, offsets_uv2=o)`.

---

## Algorithm (`auto_calibrate`)

Constants: `EPS_P = 1e-12`, `EPS_AMP = 1e-12`, `ALGORITHM_VERSION = "rms_baseline_auto_v1"`.

### 0. Reference power

```
P_ref[c] = channel_power_median[c]   # from eq_reference_neutral.json
```

### 1. Baseline score (no offsets)

For each window `w`:

1. `label = predict(w)`  (no power offsets stored)
2. Map `ANGER-LOW` → `NEUTRAL` for membership only (`for_auto_neutral_membership`)
3. Record per-channel `rms_raw[i, c]` on the **un-EQ’d** window

If no window is Neutral (after that map) → **fail** (`ok=False`, offsets stay 0).

### 2. Iterate `it = 1 … max_iters` (2.19.0: **max_iters=1**)

Let `neu` = indices where current labels are Neutral (after ANGER-LOW map).

If `neu` empty → fail.

**User Neutral power** (critical detail — always from **raw** RMS, not EQ’d RMS):

```
P_user[c] = median_i∈neu ( rms_raw[i, c]² )
```

**New offsets** (`offset_mode="any"` for 2.19.0):

```
o[c] = P_ref[c] - P_user[c]     # may be negative (can add or remove power)
```

If `offset_mode="remove_only"`: `o[c] = max(P_ref[c] - P_user[c], 0)`.

Apply `o` to **all** original windows → `wins_eq = apply_eq(windows, 0, o)`.  
Re-score: `labels, rms = score(wins_eq)` (same predict + membership map).  
(Neutral set may change; next iter would use the new `neu` indices, still with `rms_raw`.)

### 3. Persist

After the loop, store `o` as `_power_offsets_uv2`. Every later `predict(w)` does
`apply_eq_window(w, o)` **before** features / classifier / RMS enable gate.

---

## Pseudocode (agent-ready)

```python
def neutral_power_auto(windows, predict_fn, P_ref, max_iters=1, offset_mode="any"):
    # windows: list of [8, T] float arrays (pre-filtered)
    rms_raw = np.stack([np.sqrt(np.mean(w**2, axis=1)) for w in windows])  # [N,8]
    labels = [map_anger_low(predict_fn(w)) for w in windows]  # no EQ yet

    if "NEUTRAL" not in labels:
        return zeros(8), ok=False

    o = zeros(8)
    for it in range(max_iters):
        neu = [i for i, lab in enumerate(labels) if lab == "NEUTRAL"]
        if not neu:
            return o, ok=False
        P_user = np.median(rms_raw[neu] ** 2, axis=0)
        o = P_ref - P_user
        if offset_mode == "remove_only":
            o = np.maximum(o, 0.0)
        wins_eq = [apply_eq(w, o) for w in windows]
        labels = [map_anger_low(predict_fn(w)) for w in wins_eq]
    return o, ok=True

def apply_eq(w, o):
    rms = np.sqrt(np.mean(w**2, axis=1))
    P = rms**2
    target_P = np.maximum(P + o, 1e-12)
    scale = np.sqrt(target_P) / np.maximum(rms, 1e-12)
    return w * scale[:, None]

def map_anger_low(lab):
    return "NEUTRAL" if lab == "ANGER-LOW" else lab
```

Production entry point:

```python
pred = Predictor.from_release_dir(release)  # or variant="short"
pred.set_subject_context(windows)           # runs Auto, stores offsets
out = pred.predict(window)                  # applies o then classify + gate
```

---

## What Auto is / is not

| Is | Is not |
|---|---|
| Per-recording power offset toward lab Neutral median power | Per-window adaptive filter |
| Uses **predicted** Neutrals (pre-EQ first pass; gated labels) | Uses only labeled Neutral ground truth |
| Gains = 0 (offset-only) in Auto | Same as optional manual dB gains in the EQ tool |
| Applied before features on every predict after context | A substitute for RMS enable gates |

---

## Failure modes

- No Neutral after first classify → `ok=False`, offsets 0, predictions run ungained.
- Neutral set empties mid-iteration → stop, keep last offsets, `ok=False`.
- Missing `eq_reference_neutral.json` → release load / `set_subject_context` errors.

---

## Files in release 2.19.0

| File | Role |
|---|---|
| `eq_reference_neutral.json` | Lab Neutral `channel_rms_median` / power |
| `config.json` → `neutral_power_auto` | `max_iters`, `offset_mode`, `algorithm_version` |
| `exg_emotion/.../neutral_power_auto.py` | Source of truth |

Headless / diagnostic twin: `scripts/rms_baseline_calibrate.py` (same `rms_baseline_auto_v1` math; tool may use higher `max_iters`).
