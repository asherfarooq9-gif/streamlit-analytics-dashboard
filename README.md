# Streamlit Analytics Dashboard

Compare model runs from an MLflow CSV export. Filter by model and run status, rank
runs by a selected metric and direction, inspect score trends, compare up to four
runs, and download the complete ranked subset.

The bundled CSV contains **synthetic illustration values**. Project 4 had no
results available during development. Upload a real export to view actual runs.

## Run locally

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run --locked streamlit run src/mlflow_dashboard/app.py --server.address 127.0.0.1
```

Open the local URL from Streamlit. The demo needs no tracking server, LLM, API
keys, or external data access. The upload is parsed in the serving process and
the dashboard does not persist the file. Run the app locally for private results.

## Import Project 4 results

On a machine that already has access to your Project 4 tracking store and has
MLflow installed, export runs from the experiment of interest.

```python
import mlflow

# Set the tracking URI with MLFLOW_TRACKING_URI when needed.
runs = mlflow.search_runs(experiment_ids=["YOUR_EXPERIMENT_ID"], max_results=10_000)
runs.to_csv("project-4-runs.csv", index=False)
```

Upload `project-4-runs.csv` using **MLflow runs CSV**. The dashboard expects this
subset of MLflow's tabular format.

| Column | Format |
| --- | --- |
| `run_id` | Unique, nonempty text |
| `status` | `FINISHED`, `RUNNING`, `FAILED`, `KILLED`, or `SCHEDULED` |
| `start_time` | Timezone-aware ISO 8601 timestamp |
| `metrics.<name>` | One or more metric columns. A blank cell means unrecorded |
| `params.model` | Optional model display name |
| `tags.mlflow.runName` | Optional fallback display name |

The parser permits up to 10,000 rows, 128 unique columns, and a 2 MiB UTF-8 input.
Unused columns are ignored. Timestamps are normalized to UTC. The latest metric
per run is represented, according to MLflow's `search_runs` export semantics.

## Read the comparison

- Select **Lower is better** for error, latency, and any metric minimized by your experiment.
- With **FINISHED** selected, partially completed runs stay outside the default comparison.
- Blanks count as matching runs under the filters and are excluded from score summaries.
- Ranks use the chosen direction and break ties by run ID. The median is the median
  of recorded scores in the filtered set.
- The trend chart caps points at the latest 1,000 scored runs. The leaderboard shows
  the top 100 and the downloaded CSV includes every scored run under the filters.
  Formula-like text is escaped in spreadsheet exports.

Compare scores from the same evaluation split and metric definition. The dashboard
cannot determine comparability from run metadata alone.

## Checks

```sh
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked bandit -r src
```

See [interview notes](docs/interview-notes.md).

See the [local verification report](docs/verification.md) for the recorded checks.
