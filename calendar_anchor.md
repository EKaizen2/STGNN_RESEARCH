# Calendar-Anchored Training Pipeline

Specification for implementing Phase 2. Follow this document as written. Do
not reuse the current event-rank (`s_common`) pipeline, and do not fill gaps
with the old ordinal 90/10 split.

This file is the source of truth. If code and this file disagree, this file
wins until it is explicitly changed.

---

## A. Purpose

Build supervised samples in which every graph row describes the **same JSE
trading date** `t` for all 36 stocks, with **no future prices in the inputs**.

The model predicts the **next trend line(s)** after `t`: slope and duration as
event labels. Duration is a variable number, not a tensor length, and is not
forced to end on a common future date.

---

## B. Locked decisions (do not reinterpret)

| Topic | Locked choice |
|---|---|
| Clock | Shared calendar date `t`, not segment rank `k` |
| Outer split | Development region + completely held-out test |
| Walk-forward | Expanding window **inside development only**; stop before the holdout |
| Segmentation | Bottom-up PLA, same algorithm as now |
| When PLA runs | Preprocessing, once per sample/fold, **not** inside the training loop |
| Input PLA | Causal: only the 21 trading days ending at `t` |
| Target PLA | Separate: only prices from `t` forward, inside the allowed region |
| Per-stock PLA error `ε_n` | Independent `ε` per ticker, calibrated once on the first 50% of that ticker's own finite development closes, then frozen for every fold and holdout |
| Normalization | Train-only mean/std per fold; freeze and apply unchanged to val and test |
| Test freeze | Holdout uses frozen `ε_n`, frozen scalers, frozen graph, and frozen model weights. Never refit on test |
| Input window | `W` trading days ending at `t`. Set `dataset_params.window_size` in `hyperparameters.json`; CLI `--window` overrides. Default 21 if both are omitted. Never shrink `W` to fit a target |
| Sample stride | One sample per trading day; windows overlap on 20 days. Overlap of consecutive samples is allowed |
| Variable input segments | Left-pad zeros to `K_max = 20` plus `trend_mask`; never repeat a segment |
| Input clip | Clip a segment that overlaps the **input window** edge or fold edge and **recompute** slope/duration. This is an input breakpoint only |
| Active input segment | Partial slope and elapsed duration through `t` only |
| Target | Next `H` **full** future trend events; do not clip duration at a wall |
| Fold walls | Every expanding train/val cut, the holdout start, and the end of the file. Not the next sample |
| Unfinished targets | Do not cut the label. Skip anchors in the last `D` days before each wall. `D` = 99th percentile of **training** durations |
| Coverage rule | After the `D` skip: keep a date only when every stock that has started trading has a finished target. The legacy 32/36 scalar is used only by caches without `listed_count` |
| Unused labels | Unlisted stocks remain blank with `target_mask = 0`; a listed stock with an unfinished target causes the whole date to be dropped |
| Invalid input | `node_mask = 0`; its input tensor is zero and its target is excluded from loss. Current predictors do not explicitly renormalize spatial adjacency by `node_mask` |
| Spatial mixing for trend tokens | The model sees the line sequence. The last line ends at `t`. Earlier slots are not the same date across stocks |
| Models | Still STGNNs with **shared** temporal weights across nodes |
| Retired | `s_common`, `trim_policy="last"`, ordinal 90/10 split, old processed caches |

Online / Blem-style PLA is optional later. Do not require it for this build.
The default is prefix-causal bottom-up PLA.

---

## C. Data, panel, calendar

### C.1 Source

- Prices: `datasets/jse_data.csv`
- Columns include `Date`, `Ticker`, `close`, and other daily fields
- Load with the existing multi-ticker loader so each ticker is a date-indexed
  frame

### C.2 Panel

Use the 36 `kept_tickers` from
`hyperparameters/segmentation/jse_data_bottomup_segment_manifest.json`.
DNN and STGNN train this exact set.

**Restored:** `RMHJ.J`. It spans the full shared calendar (2005-08-25 to
2025-05-30, 4939 trading days). The event-rank pipeline dropped it because
full-history PLA produced only 105 segments, below `s_min_floor = 1000`.
Calendar-anchor samples are trading days, not segment counts, so RMHJ is in.

**Dropped (same four names for DNN and STGNN):**

| Ticker | Listed | Own trading days | Why it cannot enter the study |
|---|---|---|---|
| `BHGJ.J` | 2022-04-28 | 771 | Entire listing is after the shared holdout start (2021-06-08). Zero development prints. First own-series train slice is 123 days, which is not `> W+5` at `W=300`. |
| `MCGJ.J` | 2019-05-28 | 1502 | First own-series walk-forward train slice is 240 days; `W=300` requires `> 305`. |
| `NRPJ.J` | 2017-10-05 | 1911 | First own-series train slice is exactly 305 days; the guard is `init_train_end <= W+5`. |
| `PRXJn.J` | 2019-12-04 | 1369 | First own-series train slice is 219 days; `W=300` requires `> 305`. |

DNN builds each ticker on that ticker's own dates, so those four cannot form a
`W=300` causal first train fold. STGNN uses the union calendar and would not
crash, but both model classes must use the same names for a fair comparison.
Do not add or drop tickers using validation or test outcomes. Node order is
the sorted `kept_tickers` list, length `N = 36`.

### C.3 Shared trading calendar `T`

1. Build `T = [t_0, ..., t_M]` as the ordered unique trading dates needed for
   the panel. Prefer an official JSE session calendar if available. If not,
   use the union of dates that appear for the 36 stocks, then treat a missing
   stock print on a date in `T` as missing data, not as a new holiday.
2. Index dates with `q`, so `t = T[q]`.
3. Do not assume every stock has a row on every `t`.

### C.4 Sample index

A sample exists for every `q` with `q >= 20` (need 21 input days).

```
t = T[q]
C(t) = (T[q-20], T[q-19], ..., T[q])     # length 21, inclusive
```

The next sample is `q+1`, not `q+21`:

```
sample q     input ends at T[q]
sample q+1   input ends at T[q+1]   (overlaps previous window on 20 days)
```

Every unmasked node in sample `q` shares this same `t`.

---

## D. Outer split and expanding walk-forward

### D.1 Holdout wall

Split **raw dates** before any PLA, scaling, or graph fitting.

```
Development:  T[q] <  T_test_start     (earliest 80% of dates)
Holdout test: T[q] >= T_test_start     (latest 20% of dates)
```

Write `T_test_start` into a new split manifest and do not change it for this
phase.

The holdout is **not** a walk-forward fold. It is unused for:

- training
- validation
- early stopping
- model selection
- `ε` calibration
- scaler fitting
- graph/adjacency fitting

until a single final test evaluation.

### D.2 Expanding folds (development only)

Let `D` be the ordered development dates (`< T_test_start`).

```
Fold 1: train D[0 : 20%],  validate next 10%
Fold 2: train D[0 : 30%],  validate next 10%
Fold 3: train D[0 : 40%],  validate next 10%
...
Stop when the next validation block would reach T_test_start
```

Those 20/10 figures are the defaults. Live values are
`walkforward_params.train_percent` and `val_percent` in
`hyperparameters.json` for the algorithm being run. Change them there;
the expanding-window loop and the first-fold length guard both use those
JSON values. Percentages are of **development trading days**, not of the
full dataset.
The last train fold and last validation fold must both end **strictly before**
`T_test_start`. If a candidate fold would put an anchor or a needed target
endpoint on or after `T_test_start`, do not run that fold.

For fold `k` define:

```
T_train_end[k]  = last training date of fold k
T_val_start[k]  = first validation date of fold k   (= day after T_train_end[k])
T_val_end[k]    = last validation date of fold k    (still < T_test_start)
```

A training sample of fold `k` has `t` in the training dates of fold `k`.
A validation sample of fold `k` has `t` in the validation dates of fold `k`.
A test sample has `t >= T_test_start`.

### D.3 Two different overlaps

A **sample** is one forecast at date `t`: 21 input days plus the next full
trend as the target.

Train and validation are two **groups of samples**, split by calendar date.
They are not two halves of the same sample. Consecutive training samples may
overlap each other (10 June and 11 June). That is required.

A **fold wall** is different. It is the last date of the current training,
validation, or holdout block. A training target may not use validation or
test prices. This wall exists at **every** expanding-window step, not once:

```
Fold 1: train 0–20%,  validate 20–30%     walls at 20% and 30%
Fold 2: train 0–30%,  validate 30–40%     walls at 30% and 40%
...
Last val must end before T_test_start
Holdout: t >= T_test_start                walls at T_test_start and end of T
```

Sliding-window walk-forward does **not** remove these walls. It still has a
train end and a val end at every step.

```
If t is a training date of fold k:   allowed_end = T_train_end[k]
If t is a validation date of fold k: allowed_end = T_val_end[k]
If t is a holdout date:              allowed_end = last date in T
```

The 21-day **input** may include dates from the previous fold. That is not
leakage. Do not shrink `W` to make a target fit inside the fold.

### D.4 Unfinished targets: `D` skip, then every listed stock

Do **not** cut a target at `allowed_end`. That would replace the true next
line with a shorter line created by the split.

Apply these rules **in order** at every wall. Pre-register them. Do not tune
`D` on validation or test.

A stock with no close yet stays blank. `node_mask = 0` and `target_mask = 0`.
It is not in the graph and not in the loss. It is not counted. On the day
its closes start, it is counted. On 2005-08-25 that count is 28. It becomes
32 when `BTIJ.J` lists on 2009-01-23, and 36 when `BIDJ.J` lists on
2016-08-24. Do not fill the missing closes with zeros.

**Step 1 — skip the last `D` days before the wall (main rule).**

On the current fold's **training** samples only, compute per-stock target
durations that finished inside training. Set

```
D = 99th percentile of those training durations, in trading days
```

Round `D` up to an integer of at least 1. Persist `D` with the fold
manifest.

Do not create samples whose anchor `t` lies in

```
(allowed_end - D, allowed_end]
```

Those dates are dropped for every stock. `W` stays 21 on all remaining
dates. This is purged / embargoed walk-forward: prediction time is `t`,
evaluation time is the true trend end.

**Step 2 — every stock that has started must have a finished label.**

Let `n_listed` be the number of stocks with a real close on or before the
anchor. Let `n_labelled` be how many of them have a complete legal target
(`target_mask = 1` for `H = 1`, and the target ends on or before the wall).

```
If n_labelled == n_listed and n_listed > 0:  keep the date
Otherwise:                                   drop the whole date
```

A kept date does not carry an unfinished label for a stock that has already
listed. A stock that has not listed is blank and is not a reason to drop
the date.

**Metrics.** RMSE / MAE / sMAPE use only stocks with `target_mask = 1`.
Log `n_labelled / n_listed` per date, and how many dates were removed by
`D` and by a listed stock with no finished label.

**What this is not.** It is not shrinking the 21-day history. It is not
cutting the target in two. Input trends may still be clipped at `t` (G.2);
that is an input breakpoint, not a target breakpoint.

### D.5 After model selection

Development prices may be combined for a final refit. The holdout still stays
out of every expanding window. Evaluate test once. Do not retune on test.

---

## E. Per-stock error protocol, frozen parameters, frozen test stats

Each stock keeps its **own** PLA error threshold `ε_n`. Do not use one global
`ε` for all 36 stocks. JSE prices and volatility differ by ticker, so a shared
threshold would over-segment some names and under-segment others.

Do **not** reuse
`hyperparameters/segmentation/jse_data_bottomup_segment_manifest.json` for
`ε_n`. That file was fit on the full history, including the holdout.

`preprocessing/calendar_dataset.py` searches each stock's own `ε_n` on the
first 50% of that stock's own development prints. See E.1. Do not call the
old full-history calibrator. Do not use one shared 2005–2008 window for a
stock that had not listed yet.

### E.1 Calibrate `ε_n` on that stock's own development prints

For each stock `n`:

1. Take that stock's finite closes strictly before the holdout.
2. Keep the first 50% of those prints, at least 21 when the stock has that
   many (`development_fit_closes`). Search `ε_n` so the median PLA duration
   on that slice falls in `[5, 15]` trading days, closest to 10
   (`calibrate_epsilon`, `DURATION_BAND`, `DURATION_TARGET`).
   The primary grid is `np.logspace(2, 8, 20)` (absolute SSE in `[100, 1e8]`).
   If every candidate has fewer than 3 segments, or the median duration stays
   above 15 even at 100, continue the same score on values below 100. That
   fallback is for low-priced names such as `RMHJ.J` (rands, not cents). Do
   not reuse the full-history manifest `error` values. Do not default to
   `10000`. Do not target the old full-history count of 1500–2000 segments.
3. Freeze that `ε_n` for every later development date and for the holdout.
   Validation and test must not search a new error. A stock with fewer than
   21 development prints keeps a missing epsilon and stays masked.

This freeze is leakage-safe. It does not re-search `ε_n` on each larger
training window. Input mean and std are still fit on each fold's own training
rows and frozen for that fold's validation.

If calibration fails for stock `n` on this training slice, keep the ticker in
the 36-node panel, set `node_mask[n] = 0` for that fold, and do not invent an
`ε` from validation or test prices.

### E.2 Freeze list (fit on train, apply elsewhere)

Fit the following on fold-`k` **training samples only**, then freeze:

| Object | Fit on | Frozen copy used for |
|---|---|---|
| `ε_n` | first 50% (at least 21 when available) of ticker `n`'s own finite development closes | every development fold and holdout |
| Input mean `μ` | training `X` of fold `k` | val `X` and test `X` |
| Input std `σ` | training `X` of fold `k` | val `X` and test `X` |
| Skip-index set | declared feature names, not data-driven on val/test | val and test |
| Graph / adjacency if estimated | training period of fold `k` | val and test |
| Model weights | training loss of fold `k` | val scoring; chosen weights go to test |
| Early-stop epoch | validation loss of fold `k` | not retuned on test |

Use the existing helpers:

- `compute_window_normalization_stats` on training `X` only
- `apply_window_normalization` to validation and test with those frozen `μ, σ`
- `skip_normalize_indices` for names such as `volatility_30d`,
  `volatility_60d`, `daily_return` (do not z-score those channels)
- `normalize_test_inputs` / `normalization_stats_for_test` so test uses the
  frozen train (or final trainval-refit) stats, never test-set stats

Do not recompute `μ, σ` on validation. Do not recompute `μ, σ` on test. Do not
use `.bfill()` from a later date.

### E.3 Holdout test: apply frozen objects only

When scoring the holdout (`t >= T_test_start`):

1. Load the same per-stock `ε_n` frozen by E.1.
2. Build test inputs and test targets with that frozen `ε_n`. Do not
   recalibrate on test closes.
3. Apply the frozen training (or trainval-refit) `μ, σ` to test `X`.
4. Load frozen model weights. Do not continue training on test.
5. Do not update skip-indices, graph hyperparameters, or early-stop rules.

Allowed on test: forward pass, masked loss/metrics, plots.

Forbidden on test: `calibrate_error_for_ticker`, scaler `.fit`, adjacency
refit, optimizer steps, hyperparameter search.

If a final development refit is used, its `μ, σ` may be fit on the refit
training slice (`< T_test_start`) after model selection. `ε_n` is not
recalibrated. Those frozen refit objects are then applied to test exactly as
in `evaluation/test_normalization.py`.

---

## F. When PLA runs

PLA is **preprocessing**.

1. Calibrate each per-stock `ε_n` once as in E.1 and freeze it.
2. For every sample date `t` used by that fold, build `X` and `Y` with that
   frozen `ε_n` and store them.
3. Fit `μ, σ` on the stored training `X` only; freeze them.
4. Training reads stored tensors. It must not re-run PLA or re-fit scalers
   each epoch.

Rebuild stored tensors if `W`, `H`, `ε`, or fold dates change. Do not reuse
`stgnn/processed_data` files from the event-rank pipeline.

---

## G. Input construction (causal)

For stock `n` and anchor `t = T[q]`:

### G.1 Collect the 21-day price window

```
idx = integer positions 0..20 corresponding to C(t)
P_in[r] = close of stock n on C(t)[r], if present
```

If the close on day `r` is missing, `obs_mask[n, r] = 0`. Do not forward-fill
from a later day. Do not back-fill from a future day.

`node_mask[n] = 1` only if there are enough valid observations in `C(t)` to
run PLA (at least 2 valid closes). Otherwise `node_mask[n] = 0`, zero the
input, and exclude the node from spatial mixing and from loss.

### G.2 Input PLA

Using only the observed closes in `C(t)` and frozen `ε_n`:

```
segments_in = bottom_up_pla(P_in, ε_n)
```

Use the existing bottom-up implementation
(`stgnn_bottomup_segment` / `segment_close_series`). It must not receive any
price after `t`.

For each returned segment `[x0, y0, x1, y1]` in **window coordinates**:

- Clip `x0` up to `0` if it would start before the window.
- Clip `x1` down to `20` (the anchor) if needed. The input PLA has no dates
  after `t`, so `x1` should already be `<= 20`.
- After clipping, if `x1 <= x0`, discard the segment.
- Recompute:

```
slope_deg = atan((P[x1] - P[x0]) / (x1 - x0)) * 180 / pi
duration  = x1 - x0 + 1
```

This matches the current slope/duration definitions. Do not use a slope that
was fitted with prices outside `C(t)`.

The last input segment is the active trend at `t`. Its duration is elapsed
length through `t`, not the unknown future full length.

### G.3 Trend tokens and padding

Let `S_n(t)` be the clipped input segments in time order, `m = len(S_n(t))`.

`K_max = 20`. If `m > 20`, keep the **most recent** 20 (should not happen if
minimum PLA length is 2 points in 21 days; still guard).

Left-pad:

```
X_trend[n, k, :] = 0 and trend_mask[n, k] = 0   for k = 0 .. 20-m-1
X_trend[n, k, :] = token(S_n[k - (20-m)])
trend_mask[n, k] = 1                            for k = 20-m .. 19
```

Do **not** repeat the latest segment to fill pads.

Each real token is:

```
[slope_deg, duration, start_offset, end_offset, clipped_flag]
```

Offsets are trading-day distances from `t`:

```
start_offset = idx(segment_start) - idx(t)    # 0 at t, negative if earlier
end_offset   = idx(segment_end)   - idx(t)
clipped_flag = 1 if the segment was clipped at the left edge or at t, else 0
```

Pad tokens are the zero vector. They are not real flat trends. Attention,
pooling, and loss must ignore `trend_mask == 0`. Graph mixing must not treat a
pad as a contemporaneous neighbour event.

### G.4 `pointdata` stream

```
X_point[n, r, :]  r = 0..20, date = C(t)[r]
```

Channel 0 is the close on that day. Channels 1..6 are the causal trend signals
at that same day, computed only from prices `<=` that day:

```
roll_slope_deg_w21, roll_slope_bin_w21,
move_up_d1, move_up_d2, move_up_d5, move_dir_3cls_w21
```

No future fill. A day without a full look-back stores 0 for the missing
signals. This axis **is** calendar-aligned across stocks.

### G.5 Feature modes

CLI names remain `pointdata`, `trend`, `pointrend`.

| Mode | Tensor |
|---|---|
| `pointdata` | `[num_samples, 36, 21, 7]` close + the six signals on each day |
| `trend` | stored `[num_samples, 36, 20, 11]`. Each step is one PLA line (5 fields) plus the six signals on the day that line ends. Pad rows stay 0 |
| `pointrend` | stored `[num_samples, 36, 20, 13]`. Each step is one PLA line, its start close, its end close, and the six signals on the day that line ends |

`--eng` is that layout and is the default. `--raw` drops the six signals, so pointdata is close only and trend or pointrend is the line geometry (pointrend still stores the start and end closes). `--csv` uses the numeric CSV columns instead of the six signals. Trend and pointrend still put the line geometry in front of those columns.

The 21 days are the window the lines are drawn on. They are not the model
time axis for `trend` or `pointrend`.

For each sample, `K` is the largest number of lines any stock has inside that
window. The batch the model sees has length `K` (or the max `K` in the batch).
A stock with fewer lines is zero-padded on the left, so the last step is the
line that ends at `t`. Do not place one line on a calendar day and zero-fill
the other days. Do not collapse the lines into one vector on day `t`.

The stored array is right-aligned at 20 only so every sample has one
rectangle. Training crops each batch to that batch's max line count before
the forward.

### G.6 Prefix invariance

`X` built from prices through `t` must be unchanged if later prices are
appended and `X` is rebuilt for the same `t`.

---

## H. Target construction (future events)

Targets are built by a **second** PLA call. They are not the next tokens of
the input PLA.

### H.1 Allowed future prices

For stock `n`, sample date `t`, and the sample's `allowed_end` from D.3–D.4:

```
P_future = closes of n on dates tau where t <= tau <= allowed_end
```

Do not use any price after `allowed_end`. Do not use holdout prices for a
train or validation label.

### H.2 Target PLA

```
segments_out = bottom_up_pla(P_future, ε_n_frozen)
```

Take the first `H` **complete** segments returned, in order. Each event `h`
has its natural slope and duration from that future PLA, using the same
formulas as G.2. Do not cap duration at 21. Do not force a common end date.

Primary experiments: `H = 1`. Also support `H ∈ {5, 10}`.

```
Y[n, h, 0] = slope_deg of future segment h
Y[n, h, 1] = duration of future segment h
```

Store `target_start[n, h]` and `target_end[n, h]` as calendar dates for tests.

### H.3 Do not clip illegal targets; apply D.4

Every legal target must extend **beyond** `t`. That is the next trend, and it
is allowed to overlap later **samples**. It is not allowed to finish after
`allowed_end`.

If future PLA yields fewer than `H` complete segments inside
`[t, allowed_end]`, or segment `h` would need prices after `allowed_end`,
do **not** shorten it to `allowed_end`. Follow D.4:

1. Do not create anchors in the last `D` days before the wall.
2. On remaining dates, drop the date unless every stock that has started
   trading has a complete target.
3. Stocks that have not listed remain blank with `node_mask = 0` and
   `target_mask = 0`; they do not count against coverage or enter loss/metrics.

If `node_mask[n] = 0`, its stored input is zero and it is excluded from loss.
The current STGNN forwards do not receive `node_mask`, so they do not
explicitly remove that node from, or renormalize, spatial message passing.

### H.4 Why two PLA runs

- Input PLA: trend structure visible by `t`
- Target PLA: the next full line(s) after `t`

Future prices in `Y` are allowed. Future prices in `X`, `ε`, scalers, graphs,
or model selection are not.

---

## I. Masks and loss

For each sample:

| Mask | Meaning | Graph | Loss |
|---|---|---|---|
| `obs_mask[n, r]` | close present on input day `r` | n/a | n/a |
| `trend_mask[n, k]` | token `k` is a real input segment | used for line count/cropping; padded token values are zero | n/a |
| `node_mask[n]` | stock has a valid causal input | stored input is zero when 0; no explicit adjacency masking | implied by `target_mask` |
| `target_mask[n, h]` | event `h` is a complete legal label | **do not** remove node | include iff 1 |

Loss for sample `i`:

```
L = mean over n,h of 1[target_mask[n,h]=1] * l(Yhat[n,h], Y[n,h])
```

If the denominator is 0, skip the sample.

`target_mask` is set only when the node has a valid input, so this loss mask
also excludes invalid nodes. A stock with a missing label
but a valid input remains a neighbour.

---

## J. Model contract

### J.1 Shapes

```
X_point     [B, 36, 21, 7]         # close + six signals, one step per day
X_trend     [B, 36, K, 11]         # K = max lines in the batch; 5 fields + six signals at each line's end
X_pointrend [B, 36, K, 13]         # line geometry, start close, end close, six signals at the line's end
Y           [B, 36, H, 2]          # H=1 may be stored as [B, 36, 2]; the next trend after t
trend_mask  [B, 36, 20]            # stored alignment; the forward uses the last K columns
line_count  [B]                    # max real lines across the 36 stocks
node_mask   [B, 36]
target_mask [B, 36, H]
anchor_date [B]                    # same t for all nodes
```

### J.2 STGNN forward (trend / pointrend)

The time axis is the PLA lines inside the 21-day window. If the stock with
the most lines in a sample has 5, that sample's sequence length is 5, and
those 5 lines cover the window. Stocks with fewer lines have zeros in the
leading steps. The label `Y` is still the next full trend after `t`.

`pointrend` does not add a second 21-day stream. Each line carries the prices
at its own start and end, so the sequence is the piecewise path across the
window.

Slot `k` is not the same calendar date on every stock. The last slot is the
line that reaches `t` for every stock that has at least one line.

For `pointdata`, a graph layer at daily index `r` is allowed because `r` is
the same date for every unmasked node. Each day carries close and the six
signals.

LSTM/TCN baselines use the same stored samples. They ignore spatial mixing
but must use the same masks and the same `Y`.

### J.3 Alignment that must hold

Required:

- all unmasked nodes in a row share `anchor_date`
- every input feature date `<= t`
- target events that are used finish `<= allowed_end` and start at or after `t`

Not required:

- equal target end dates across stocks

---

## K. Walk-forward training loop

For fold `k = 1, 2, ...` while the validation block fits before `T_test_start`:

1. Use the frozen per-stock `ε_n` from E.1. Do not refit it on a later fold,
   and do not refit it on the holdout.
2. Compute `D` from fold-`k` **training** target durations (99th percentile).
   Precompute samples with those frozen `ε_n`. Because bottom-up boundaries can
   change when later prices are appended, rebuild targets whose cached
   lookahead crosses the current train/validation wall using only prices
   through that wall. Do not create anchors in the
   last `D` days before `T_train_end[k]` or `T_val_end[k]`. Keep a date only
   when every stock that has already started trading has a finished label.
   If a step's train or validation block is empty, skip that step and try
   the next one. Never shrink `W`.
3. Fit `μ, σ` on training `X` only. Freeze them. Apply the same `μ, σ` to
   validation `X`. Do not fit scalers on validation.
4. Train with loss masked as in I. Early-stop on validation dates of fold `k`
   only. Validation labels must also finish by `T_val_end[k]` and before
   `T_test_start`.
5. Expand: next fold's training window is the previous train plus the previous
   validation block.
6. Keep the per-stock `ε_n` frozen. Re-fit `μ, σ` on the **new larger training
   window only**. Do not carry validation scaler stats into the next fold
   except as ordinary training data after they have been absorbed.

After the last development fold:

7. Freeze the chosen model weights, the last (or refit) per-stock `ε_n`, and
   the last (or refit) `μ, σ`.
8. Evaluate once on holdout samples with `t >= T_test_start`, applying those
   frozen objects as in E.3. Reuse the last fold's `D` (or recompute `D` from
   the final development-refit training durations). Skip the last `D` holdout
   anchors before the end of `T`, then keep a test date only when every
   stock that has started by that date has a finished label.
9. Do not retune, re-calibrate, or re-fit normalization on test.

Overlapping **input** history across consecutive samples is not leakage.
The mandatory target rule is D.4 (`D` skip, then every listed stock, never
clip labels).

---

## L. Acceptance tests

Implement `tests/test_calendar_alignment.py` and run it before Phase-2
training.

1. Every node with `node_mask = 1` in a sample has the same `anchor_date`.
2. Every input feature date is `<= t`.
3. Rebuilding `X(t)` after appending later prices leaves `X(t)` unchanged.
4. Used targets have start `>= t` and end `> t`.
5. No train/validation used target ends after that fold's `allowed_end`.
5b. No kept anchor lies in the last `D` days before that fold's wall, with
    `D` computed from training durations only.
5c. Every kept date has a finished label for every stock that has already
    started trading. A stock with no close yet is blank and is not counted.
5d. `W` is 21 on every kept sample; it is never reduced to fit a target.
6. No train/validation anchor or used target date is `>= T_test_start`.
7. No expanding fold uses a date `>= T_test_start` for train or val.
8. `pointdata` time length is 21 with 7 channels. `trend` and `pointrend`
   are stored right-aligned at 20 lines (11 and 13 channels). A batch is
   cropped to the max line count in that batch. Shorter stocks are zeros.
   The trend sequence is not written onto calendar days.
9. Positions with `trend_mask = 0` are zeros and do not affect loss.
10. No stock's latest segment is repeated to fill `K_max`.
11. A stock that has not started has `node_mask = 0` and `target_mask = 0`.
    It is absent from the graph and from the loss. A kept date has a
    finished label for every stock that has started.
12. Each stock has its own `ε_n`, fit on the first 50% of that stock's own
    development prints and frozen before the holdout. Validation and test
    PLA reuse those frozen values.
13. Validation and test `X` are scaled with frozen training `μ, σ`. Test
    mean/std are never computed from `X_test`.
14. Holdout evaluation loads frozen `ε_n`, frozen `μ, σ`, and frozen weights;
    it does not call `calibrate_error_for_ticker` or scaler `.fit`.
15. Missing observations are not filled from the future.
16. Sample stride is 1 trading day among **kept** anchors. Consecutive kept
    dates may skip embargoed wall days.
17. Fold logs record unfinished-target counts at each wall, dates removed by
    `D`, dates removed because a listed stock lacks a finished label, and
    per-date coverage.

---

## M. Implementation order

1. Calendar `T`, panel of 36 tickers, split manifest with `T_test_start` and
   development fold dates.
2. One leakage-safe per-stock `ε_n` calibration on each ticker's own early
   development prints; persist and freeze the 36 values.
3. Per-sample causal 21-day input PLA, clip-and-recompute, right-align up to
   20 lines. Each batch is then cropped to the longest line sequence in it.
4. Per-sample future PLA for `H` full events with the **same frozen** `ε_n`.
   Apply D.4: `D` skip, require every listed stock, keep unlisted stocks
   masked; never clip labels.
5. `pointdata` / `trend` / `pointrend` tensors and all masks.
6. Train-only `μ, σ`; apply frozen stats to val and test.
7. Temporal-then-spatial model adapters; masked loss.
8. Tests in L, including frozen-`ε` and frozen-norm checks.
9. Smoke-run LSTM/TCN and one STGNN on one fold, then full Phase-2 runs.
10. Holdout test with frozen `ε_n`, frozen `μ, σ`, and frozen weights.

Do not reuse event-rank caches under `stgnn/processed_data`.

---

## N. Honest limitation

This pipeline removes asynchronous graph mixing. It does not by itself prove
that remaining error is spatial oversmoothing. After it works, compare full
STGNN against the temporal-only path on these same samples.

---

## O. Explicit non-goals / forbidden shortcuts

Do not:

- segment the full 20-year series, then split
- use `segments[-s_common:]`
- split 90/10 on ordinal sample index
- run PLA on the whole test set and use those segments as early test inputs
- restart every stock's trend at `T_test_start`
- pad inputs by repeating the last trend
- clip a target to a fold date
- shrink `W` so a target fits inside the fold
- fill a missing close with zero so an unlisted stock looks like a flat price
- keep a date when a stock that has already listed has no finished label
- count a stock that has not listed yet against the coverage rule
- skip the `D` embargo and rely only on leftover masking when many stocks
  would be unfinished
- treat consecutive-sample overlap as a fold wall
- convert `H` events into `3H` calendar days
- assume 21 segments means 63 days
- use one global PLA error for all stocks
- fit `ε_n` or `μ, σ` on validation or test
- recompute test-set normalization statistics
- unfreeze model weights, `ε_n`, or scalers during holdout scoring
- re-run PLA inside each training epoch
- give trend-token index `k` to a spatial layer as if it were a shared date
