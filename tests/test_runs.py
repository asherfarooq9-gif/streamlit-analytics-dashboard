import csv
import io
from datetime import UTC, datetime

import pytest

from mlflow_dashboard.runs import ExportError, download_csv, parse_export, rank_runs, summarize

HEADERS = "run_id,status,start_time,params.model,metrics.rmse,metrics.accuracy\n"


def test_import_normalizes_time_and_distinguishes_missing_scores():
    data = (
        HEADERS
        + "a,FINISHED,2026-08-04T08:00:00-04:00,Lasso,0.24,0.8\n"
        + "b,FAILED,2026-08-05T12:00:00Z,Ridge,,\n"
    )
    result = parse_export(data.encode())

    assert result.metrics == ("accuracy", "rmse")
    assert result.runs[0].started_at == datetime(2026, 8, 4, 12, tzinfo=UTC)
    assert result.runs[0].values == {"rmse": 0.24, "accuracy": 0.8}
    assert result.runs[1].values == {}


def test_rank_ties_sort_by_id_and_summaries_only_use_scored_rows():
    data = (
        HEADERS
        + "b,FINISHED,2026-08-04T12:00:00Z,Ridge,0.2,\n"
        + "a,FINISHED,2026-08-05T12:00:00Z,Ridge,0.2,\n"
        + "c,FINISHED,2026-08-06T12:00:00Z,Lasso,0.4,\n"
        + "d,FINISHED,2026-08-07T12:00:00Z,Lasso,,\n"
    )
    runs = parse_export(data.encode()).runs
    ranked = rank_runs(runs, "rmse", minimize=True)

    assert [run.run_id for run in ranked] == ["a", "b", "c"]
    assert [run.run_id for run in rank_runs(runs, "rmse", minimize=False)] == ["c", "a", "b"]
    assert summarize(ranked, "rmse").median == 0.2
    assert summarize(ranked, "rmse").scored_count == 3
    assert summarize([], "rmse").best is None


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (b"", "at least one byte"),
        (b"\xff", "UTF-8"),
        (b"run_id,metrics.rmse\n", "Required columns"),
        (b"run_id,status,start_time\n", "metrics"),
        (b"run_id,status,start_time,run_id\n", "unique CSV headers"),
        ((HEADERS + 'a,FINISHED,"unfinished').encode(), "malformed"),
        ((HEADERS + "a,FINISHED,2026-08-04T12:00:00Z,Lasso\n").encode(), "wrong number"),
        ((HEADERS + "a,PENDING,2026-08-04T12:00:00Z,Lasso,0.2,\n").encode(), "recognized"),
        ((HEADERS + "a,FINISHED,2026-08-04T12:00:00,Lasso,0.2,\n").encode(), "timezone-aware"),
        ((HEADERS + "a,FINISHED,2026-08-04T12:00:00Z,Lasso,NaN,\n").encode(), "finite"),
        ((HEADERS + "a,FINISHED,2026-08-04T12:00:00Z,Lasso,wrong,\n").encode(), "numeric"),
        (
            (HEADERS + "a,FINISHED,2026-08-04T12:00:00Z,Lasso,0.2,\n" * 2).encode(),
            "Duplicate run_id",
        ),
    ],
)
def test_invalid_exports_return_bounded_diagnostic(body, error):
    with pytest.raises(ExportError, match=error):
        parse_export(body)


def test_excel_export_escapes_literal_user_text():
    data = HEADERS + '=row,FINISHED,2026-08-04T12:00:00Z,"+name, with comma",0.2,\n'
    runs = list(parse_export(data.encode()).runs)
    row = list(csv.DictReader(io.StringIO(download_csv(runs, "rmse"))))[0]
    assert row["run_id"] == "'=row"
    assert row["params.model"] == "'+name, with comma"
    assert row["metrics.rmse"] == "0.2"


def test_header_only_export_is_valid():
    assert parse_export(HEADERS.encode()).runs == ()
