# Trend Prediction Pipeline (DNN + STGNN)

This repository contains two independent pipelines for trend prediction:
- STGNN (GWN, ASTGCN, TCGPN, STGAT, DyGraphformer, MaGNet): multi-ticker spatial-temporal models
- DNN (LSTM / TCN): single-ticker temporal models

Features
- pointdata: 21 calendar closes plus six causal trend signals
  (roll_slope_deg_w21, roll_slope_bin_w21, move_up_d1, move_up_d2, move_up_d5, move_dir_3cls_w21)
- trend: the PLA lines inside that 21-day window, plus those six signals on the day each line ends
- pointrend: the same PLA lines, each carrying its start close, end close, and the six signals.
  For each sample the sequence length is the most lines any stock has in the window.
  Stocks with fewer lines are zero-padded. The sequence is not a 21-day calendar.

Input feature modes (use exactly one; default is eng if none passed)
- `--eng`: close or PLA lines, plus the six causal signals
- `--raw`: close only for pointdata; PLA-line geometry only for trend and pointrend
- `--csv`: numeric CSV columns only; trend and pointrend also keep the PLA-line geometry

Slope representation
- `--slope-mode signed` (default): targets = [slope_deg in [-90,90], duration]
- `--slope-mode dir_mag`: targets = [direction_class {0,1}, magnitude_deg, duration]
  (direction mapping: down→0, up→1)

Temporal alignment
- One sample per trading day `t`, shared by every stock.
- Input: the 21 trading days ending at `t`. Trend and point+trend turn the PLA lines
  inside that window into the model sequence (slope, duration, start offset, end offset,
  clipped flag). A sample's length is the most lines any stock has. Never a repeated segment.
- Target: the next full PLA trend after `t` (slope and duration). Labels that are not
  finished before the current fold wall are excluded. A date is kept only when enough
  stocks have a finished label (listed-count coverage for the 36-ticker STGNN
  panel, the single stock for DNN).
- Per-stock PLA error is calibrated on the first 50% of that stock's development
  closes, then frozen. The segmentation manifest is used only for the 36-ticker
  study panel (RMHJ.J in; BHGJ.J, MCGJ.J, NRPJ.J, PRXJn.J out).
- Do not reuse event-rank caches (`s_common`, last-N segment trim).

Segmentation panel
The kept-ticker list lives in
`hyperparameters/segmentation/jse_data_bottomup_segment_manifest.json`.
That file's historical epsilon values are not used for this experiment.

Training protocol (walk-forward + refit + test)
- Last 20% of calendar samples: held-out test (never used in walk-forward or grid).
- Walk-forward on the first 80% (development): initial train and val shares are
  `walkforward_params.train_percent` and `val_percent` in hyperparameters.json
  for the algorithm you run (defaults 20 and 10). `--window` overrides JSON
  `dataset_params.window_size`; omit `--window` to use the JSON value.
- Trainval refit: after walk-forward selection, refit on the development region. The last 10% of development is used only for refit early stopping.
- Test: refit model; normalization from refit train slice.
- `--nruns N`: N full WF+refit+test passes per ticker (STGNN: one panel). Final train, validation, and test metrics report mean ± population std across runs (`std=0.0` for one run); test-sample min/max bands are not reported. Use `--seed 42` and distinct seeds per run (42, 43, …) for stability checks.
- Test slope reporting also includes total-variation ratio (TVR) and slope-variance ratio (SVR). For H>1, TVR aggregates chronological differences independently within every horizon; SVR pools samples × horizons.

Grid search (--grid)
- DNN: walk-forward on trainval per ticker only; saves hyperparameters/grid/dnn/{slope}/{algorithm}/{feature}/{TICKER}.json
- STGNN: walk-forward on trainval for all kept tickers; saves hyperparameters/grid/stgnn/{slope}/{algorithm}/{feature}/grid.json
- No refit, no test, no final results CSV. Omit --grid for full training.

Caching
- Processed caches keyed by feature, slope_mode, W, H, feature_mode, and manifest tag (e.g. manifest_sc768).
- Stale caches (window/horizon/manifest mismatch) trigger automatic reprocessing.
- STGNN `full` and `temporal_only` modes reuse the same processed-data cache because spatial mode changes the model, not preprocessing.

Model outputs and losses
- signed: output_dim = 2; loss = Huber(slope) + MSE(duration) (weighted)
- dir_mag: output_dim = 4; loss = CE(direction) + Huber(magnitude) + MSE(duration)
- Early stopping / best checkpoint: weighted validation RMSE (slope + duration)

Output locations (default --save)
Each run is stored under model class, slope mode, model name, then feature.
DNN continues one more level to the stock. STGNN keeps one shared model, so
learning curves, adjacency, and centrality stay at the feature level, and each
stock has its own results, predictions, and forecast plots. Panel-wide files
go in `_ACROSS`. A temporal-only run uses `{algorithm}_temporal_only` as the
model name, so it does not overwrite the full spatial model.

- Processed data: processed_data/dnn/{feature}/, stgnn/processed_data/{feature}/
- DNN checkpoints: models/checkpoints/dnn/{slope_mode}/{algorithm}/{feature}/{ticker}/
- STGNN checkpoints: models/checkpoints/stgnn/{slope_mode}/{algorithm}/{feature}/
- DNN results: results/dnn/{slope_mode}/{algorithm}/{feature}/{ticker}/
  and results/dnn/{slope_mode}/{algorithm}/{feature}/_ACROSS/
- DNN predictions: .../{ticker}/prediction/
- STGNN per-stock results: results/stgnn/{slope_mode}/{algorithm}/{feature}/{ticker}/
- STGNN per-stock predictions: .../{ticker}/prediction/
- STGNN across-stock metrics, graph summary, and predictions:
  results/stgnn/{slope_mode}/{algorithm}/{feature}/_ACROSS/
  and .../_ACROSS/prediction/
- Plots: plots/{dnn|stgnn}/{slope_mode}/{algorithm}/{feature}/
  DNN learning curves and forecasts are under {ticker}/train_val and {ticker}/targets.
  STGNN learning curves are under train_val; forecasts under targets/{ticker};
  adjacency under adj_matrix; centrality under centrality.
- Grid configs: hyperparameters/grid/{dnn|stgnn}/{slope_mode}/{algorithm}/{feature}/

File names include dataset, feature, segmentation, error, model, slope mode,
feature mode (eng/raw/csv), window, horizon, number of runs, and seed.

Environment
  conda activate lab_env
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

Temporal-only comparison setup

Default manifest (both dnn_main and stgnn_main): hyperparameters/segmentation/jse_data_bottomup_segment_manifest.json
Override with --segment-manifest /path/to/other.json if needed.

DNNs are already temporal-only baselines: each ticker is trained independently, so
`dnn_main.py` intentionally has no `--spatial-mode` option.

DNN LSTM and TCN for one ticker (three complete WF + refit + test runs each):
  for algorithm in lstm tcn; do
    python3 dnn_main.py \
      --dataset jse_data --feature trend --algorithm "$algorithm" \
      --eng --node ABGJ.J --window 21 --horizon 1 --slope-mode signed \
      --nruns 3 --seed 42 --deterministic --save
  done

DNN LSTM and TCN for the project-configured ticker panel (the `TICKERS` list in
`dnn_main.py`; use `--nodes A,B,C` to override it):
  for algorithm in lstm tcn; do
    python3 dnn_main.py \
      --dataset jse_data --feature trend --algorithm "$algorithm" \
      --eng --window 21 --horizon 1 --slope-mode signed \
      --nruns 3 --seed 42 --deterministic --save
  done

All six STGNN temporal-only ablations (multi-ticker panel):
  for algorithm in gwn astgcn tcgpn stgat dygraphformer magnet; do
    python3 -m stgnn.run.stgnn_main \
      --dataset jse_data --feature trend --algorithm "$algorithm" \
      --spatial-mode temporal_only --eng --window 21 --horizon 1 \
      --slope-mode signed --nruns 3 --seed 42 --deterministic --save
  done

Matched full-STGNN controls:
  for algorithm in gwn astgcn tcgpn stgat dygraphformer magnet; do
    python3 -m stgnn.run.stgnn_main \
      --dataset jse_data --feature trend --algorithm "$algorithm" \
      --spatial-mode full --eng --window 21 --horizon 1 \
      --slope-mode signed --nruns 3 --seed 42 --deterministic --save
  done

`--spatial-mode full` is the default and preserves the historical artifact
layout. `temporal_only` disables all cross-node sharing while retaining shared
temporal weights and node-wise predictions. Its artifacts use an
`{algorithm}_temporal_only` directory/name token.

DyGraphformer requires `seg_len` to divide `--window`. The default W=21 uses
`seg_len=3`; if another window conflicts with the configured value, the runner
selects and prints the nearest valid divisor before model construction.

For a multi-horizon comparison, change `--horizon 1` to the same H>1 value in
every command. TVR then aggregates chronological changes independently for all
horizons, while SVR pools all samples and horizons.

Reporting
- Every run produces one scalar RMSE, MAE, sMAPE, TVR, and SVR value per relevant output.
- Final DNN and STGNN CSV/console values are mean ± population std across runs, not std across test predictions.
- `--nruns 1` therefore reports std = 0.0.
- Combined ticker reports average tickers within each aligned run first, then compute mean/std across runs.

Additional examples

STGNN dir_mag temporal-only:
  python3 -m stgnn.run.stgnn_main --dataset jse_data --feature trend --algorithm gwn --spatial-mode temporal_only --eng --window 21 --horizon 1 --slope-mode dir_mag --nruns 3 --seed 42 --deterministic --save

DNN dir_mag:
  python3 dnn_main.py --dataset jse_data --feature trend --algorithm lstm --eng --node ABGJ.J --window 21 --horizon 1 --slope-mode dir_mag --nruns 3 --seed 42 --deterministic --save

Examples — grid search only (then train without --grid using saved JSON or hyperparameters.json)

STGNN:
  python3 -m stgnn.run.stgnn_main --dataset jse_data --feature trend --algorithm gwn --eng --window 21 --horizon 1 --grid --grid-max 40 --seed 42 --deterministic

DNN (one ticker):
  python3 dnn_main.py --dataset jse_data --feature trend --algorithm lstm --eng --node ABGJ.J --window 21 --horizon 1 --grid --grid-max 40 --seed 42 --deterministic

Notes
- DNN: `--node` or `--nodes` (each ticker trained separately). Otherwise edit
  `TICKERS` in `dnn_main.py` to resume a subset. Empty `TICKERS` trains the full
  36-ticker study panel. Names outside that panel are skipped. Do not edit
  `STUDY_PANEL_EXCLUDED` to resume a run.
- STGNN: the same 36 `kept_tickers`; segmentation method comes from the manifest when present.
- Default `--segment-manifest` is set in dnn_main.py / stgnn_main.py; PLA error is per-ticker from the manifest only (no global --error CLI).
- Calendar-anchor inclusion is the study panel in `kept_tickers` (`panel_tickers()`),
  not the old `segments >= s_min_floor` event-rank rule. `in_target_band` is informational only.

STGAT / PyTorch-Geometric (lab_env)
- Requires CUDA 11.1 libs (cudatoolkit=11.1 in lab_env). If you see
  "libcusparse.so.11: cannot open shared object file", run:
    conda activate lab_env
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
  STGAT auto-preloads conda CUDA libs when possible; reinstall with:
    conda install -c conda-forge cudatoolkit=11.1
- With default --deterministic, STGAT disables strict torch deterministic algorithms
  (torch_scatter has no deterministic CUDA scatter_add on torch 1.9). Seeds and
  cudnn deterministic mode still apply. Use --non-deterministic for fastest STGAT runs.


flowchart TB
  subgraph prep [Preprocessing]
    CSV[Raw CSV / multi-ticker dict]
    PLA[Per-stock PLA on 21 days ending at t]
    Pad[Left-pad trend tokens to 20]
    CSV --> PLA --> Pad
  end
  subgraph split [Holdout]
    TV[First 80% development]
    TE[Last 20% test — never in WF/grid]
    Pad --> TV
    Pad --> TE
  end
  subgraph train [Walk-forward on development only]
    WF[Expanding train 20% then +10% val]
    Norm[Z-norm engineered channels on train slice only]
    Fit[Adam + dual-output loss on raw targets]
    WF --> Norm --> Fit
  end
  subgraph test [Test]
    TN[Norm test with trainval-refit training-slice stats]
    Eval[Metrics on raw slope° / duration]
    TE --> TN --> Eval
  end
  TV --> WF
  Fit --> TN

REFIT without Training
python3 -m stgnn.run.stgnn_main \
  --dataset jse_data --feature pointdata --algorithm gwn \
  --spatial-mode full --eng --window 100 --horizon 1 \
  --slope-mode signed --nruns 1 --seed 42 --deterministic --save --eval-only

  python3 dnn_main.py --dataset jse_data --feature pointdata --algorithm tcn --eng --window 21 --horizon 1 --slope-mode signed --nruns 1 --seed 42 --deterministic --save

  python3 -m stgnn.run.stgnn_main --dataset jse_data --feature trend --algorithm dygraphformer --spatial-mode full --eng --window 21 --horizon 1 --slope-mode signed --nruns 1 --seed 42 --deterministic --save