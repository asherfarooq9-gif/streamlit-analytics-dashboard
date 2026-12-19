# Interview notes

## Walkthrough

1. Start the app with the synthetic fixture. Show the source banner and the
   difference between matching and scored runs.
2. Pick `inference_ms` and **Lower is better**. Walk through the best score, median,
   trend, and leaderboard.
3. Filter to one model, compare a few runs, and download the filtered CSV.
4. Explain the MLflow export contract and how to load an actual experiment.

## Decisions worth explaining

- An offline CSV boundary makes the view reproducible and keeps tracking
  credentials out of the app. API access could later sit behind a separate
  adapter for an authenticated deployment.
- The parser validates rows, rejects duplicate IDs and bad metric cells, and
  normalizes timestamps before visualization. It reports row numbers without
  echoing uploaded values.
- The rank function gives missing metrics explicit treatment and deterministic
  ordering. It leaves optimization direction to the user because arbitrary
  metric names lack a guaranteed direction.
- The chart and table have independent display caps. The exported subset preserves
  the ranking with all scored rows and escapes formula-like user text.
- AppTest exercises the Streamlit rerun path. Unit tests cover CSV parsing,
  filtering inputs, ranking, missing metrics, and export.

## Scope and follow-up

The dashboard shows run-level values and does not perform statistical comparison.
Before reporting model improvements, match data split, metric definition, and model
evaluation setup. To show within-run curves, add a separate MLflow metric-history
adapter with pagination and a documented aggregation rule.

CV phrasing: Built a Streamlit dashboard that validates MLflow run exports and
compares model metrics with reproducible filters, ranking, charts, and CSV export.
