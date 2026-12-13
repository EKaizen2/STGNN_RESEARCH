Archived results from before 2026-11-29 (LSTM, TCN, GWN, ASTGCN; W = 21, 60, 100, 300).

Produced with the earlier pipeline:
- PLA duration band 3-10 days (target 6.5)
- slope/duration input tokens z-scored
- slope Huber applied after dividing by sigma
- checkpoints chosen on validation dual-head loss

Contents: results/ (metric CSVs, prediction CSVs), plots/ (learning curves,
prediction plots, adjacency matrices, centrality graphs), logs/grid_search/,
calendar_anchor_audit.json.

Model checkpoints and preprocessed caches from that pipeline were deleted;
they are not compatible with the current code.
