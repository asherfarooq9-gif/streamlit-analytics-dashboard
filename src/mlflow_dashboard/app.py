"""Streamlit view for validated MLflow run exports."""

from hashlib import sha256
from importlib.resources import files

import altair as alt
import pandas as pd
import streamlit as st

from mlflow_dashboard.runs import (
    MAX_BYTES,
    ExportError,
    Run,
    RunExport,
    download_csv,
    parse_export,
    rank_runs,
    summarize,
)

CHART_LIMIT = 1000
TABLE_LIMIT = 100
STYLES = """
<style>
.stMainBlockContainer { max-width: 1320px; padding-top: 3rem; }
section[data-testid="stSidebar"] { border-right: 1px solid #d9e0ef; }
section[data-testid="stSidebar"] h2 { font-size: 1.15rem; }
div[data-testid="stMetric"] {
    border: 1px solid #dce3f0;
    border-radius: 12px;
    background: #fff;
    padding: 14px 16px;
}
div[data-testid="stMetricValue"] { font-size: 1.85rem; }
h1 { letter-spacing: -0.045em; }
h2, h3 { letter-spacing: -0.025em; }
</style>
"""
PALETTE = ["#4655d5", "#177c78", "#a44b88", "#a26322", "#5776a9", "#6b8036"]
DATASET_WIDGETS = ("metric", "direction", "status_filter", "model_filter", "compare_runs")


def _load_export(data: bytes) -> RunExport:
    dataset = sha256(data).digest()
    previous = st.session_state.get("run_export")
    if previous and previous[0] == dataset:
        return previous[1]

    st.session_state.pop("run_export", None)
    for key in DATASET_WIDGETS:
        st.session_state.pop(key, None)
    export = parse_export(data)
    st.session_state["run_export"] = (dataset, export)
    return export


def _number(value: float) -> str:
    return f"{value:.4g}"


def _frame(runs: list[Run], metric: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Run": [run.run_id for run in runs],
            "Model": [run.model for run in runs],
            "Status": [run.status for run in runs],
            "Started (UTC)": [run.started_at.isoformat() for run in runs],
            "Score": [run.values[metric] for run in runs],
        }
    )


def _trend(runs: list[Run], metric: str) -> None:
    latest = sorted(runs, key=lambda run: (run.started_at, run.run_id))[-CHART_LIMIT:]
    trend = _frame(latest, metric)
    model_count = trend["Model"].nunique()
    chart = (
        alt.Chart(trend)
        .mark_circle(size=95, opacity=0.82, stroke="#ffffff", strokeWidth=1)
        .encode(
            x=alt.X("Started (UTC):T", title="Run started (UTC)", scale=alt.Scale(type="utc")),
            y=alt.Y("Score:Q", title=metric, scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(range=PALETTE) if model_count <= len(PALETTE) else alt.Scale(),
                legend=alt.Legend(orient="bottom") if model_count <= 10 else None,
            ),
            tooltip=[
                alt.Tooltip("Run:N"),
                alt.Tooltip("Model:N"),
                alt.Tooltip("Status:N"),
                alt.Tooltip("Score:Q", title=metric, format=".5g"),
            ],
        )
        .properties(height=290)
    )
    st.altair_chart(chart, width="stretch")
    if len(runs) > CHART_LIMIT:
        st.caption(f"Showing the latest {CHART_LIMIT:,} runs in the chart.")


def _comparison(runs: list[Run], metric: str) -> None:
    options = {run.run_id: run for run in runs[:TABLE_LIMIT]}
    selected = st.multiselect(
        "Runs to compare",
        list(options),
        default=list(options)[: min(3, len(options))],
        format_func=lambda run_id: f"{options[run_id].model} · {run_id}",
        max_selections=4,
        key="compare_runs",
    )
    if not selected:
        st.info("Select up to four ranked runs to compare.")
        return
    rows = [options[run_id] for run_id in selected if run_id in options]
    if not rows:
        return
    st.dataframe(
        _frame(rows, metric)[["Run", "Model", "Score"]],
        column_config={"Score": st.column_config.NumberColumn(f"Score · {metric}")},
        hide_index=True,
        width="stretch",
    )


def main() -> None:
    st.set_page_config(page_title="Experiment analytics", layout="wide")
    st.html(STYLES)
    with st.sidebar:
        st.header("Data source")
        uploaded = st.file_uploader("MLflow runs CSV", type=["csv"], key="runs_csv")
        st.caption("Upload a UTF-8 runs export, up to 2 MiB.")

    st.title("Experiment analytics")
    st.caption("Compare model runs, inspect metric trends, and export ranked results.")
    if uploaded is None:
        st.info("Synthetic demo data · Illustrative values with no Project 4 measurements.")
        data = files("mlflow_dashboard").joinpath("demo.csv").read_bytes()
    elif uploaded.size > MAX_BYTES:
        st.error("CSV must be at most 2 MiB.")
        return
    else:
        st.caption(f"Source · Uploaded CSV · {uploaded.size:,} bytes")
        data = uploaded.getvalue()

    try:
        export = _load_export(data)
    except ExportError as exc:
        st.error(str(exc))
        return
    if not export.runs:
        st.info("The export has column headers and contains no runs.")
        return

    with st.sidebar:
        st.header("Run filters")
        metric = st.selectbox("Metric", export.metrics, key="metric")
        direction = st.radio(
            "Ranking direction",
            ("Higher is better", "Lower is better"),
            key="direction",
        )
        status_options = sorted({run.status for run in export.runs})
        statuses = st.multiselect(
            "Status",
            status_options,
            default=["FINISHED"] if "FINISHED" in status_options else status_options,
            key="status_filter",
        )
        models = st.multiselect(
            "Models", sorted({run.model for run in export.runs}), key="model_filter"
        )
        st.caption("Leave Models empty to include every model.")

    selected_statuses = set(statuses)
    selected_models = set(models)
    visible = tuple(
        run
        for run in export.runs
        if run.status in selected_statuses and (not selected_models or run.model in selected_models)
    )
    ranked = rank_runs(visible, metric, minimize=direction == "Lower is better")
    summary = summarize(ranked, metric)
    st.subheader("Run overview")
    columns = st.columns(4)
    columns[0].metric("Matching runs", len(visible))
    columns[1].metric("Scored runs", summary.scored_count)
    columns[2].metric(
        "Best score",
        _number(summary.best.values[metric]) if summary.best else "—",
    )
    columns[3].metric(
        "Median score", _number(summary.median) if summary.median is not None else "—"
    )

    if not visible:
        st.info("No runs match the selected filters.")
        return
    if not ranked:
        st.info("The matching runs have no recorded values for this metric.")
        return

    chart_panel, compare_panel = st.columns([2.2, 1.2])
    with chart_panel:
        st.subheader("Score by run date")
        _trend(ranked, metric)
    with compare_panel:
        st.subheader("Compare ranked runs")
        _comparison(ranked, metric)

    st.subheader("Run leaderboard")
    leaderboard = _frame(ranked[:TABLE_LIMIT], metric)
    leaderboard.insert(0, "Rank", range(1, len(leaderboard) + 1))
    st.dataframe(
        leaderboard,
        width="stretch",
        hide_index=True,
        column_config={"Score": st.column_config.NumberColumn(f"Score · {metric}")},
    )
    if len(ranked) > TABLE_LIMIT:
        st.caption(
            f"The leaderboard shows the top {TABLE_LIMIT}. The CSV includes every scored run."
        )
    st.download_button(
        "Download ranked CSV",
        data=download_csv(ranked, metric),
        file_name="mlflow-ranked-runs.csv",
        mime="text/csv",
        on_click="ignore",
    )


if __name__ == "__main__":
    main()
