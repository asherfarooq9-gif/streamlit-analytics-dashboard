"""Parse and summarize an allowlisted subset of MLflow's search_runs CSV."""

import csv
import io
import math
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from statistics import median

MAX_BYTES = 2 * 1024 * 1024
MAX_RUNS = 10_000
MAX_COLUMNS = 128
MAX_TEXT = 160
STATES = frozenset({"FINISHED", "RUNNING", "FAILED", "KILLED", "SCHEDULED"})


class ExportError(ValueError):
    """The input violates the runs CSV contract."""


@dataclass(frozen=True)
class Run:
    run_id: str
    model: str
    status: str
    started_at: datetime
    values: dict[str, float]


@dataclass(frozen=True)
class RunExport:
    metrics: tuple[str, ...]
    runs: tuple[Run, ...]


@dataclass(frozen=True)
class ScoreSummary:
    scored_count: int
    best: Run | None
    median: float | None


def parse_export(data: bytes) -> RunExport:
    if not data or len(data) > MAX_BYTES:
        raise ExportError("CSV must contain at least one byte and be at most 2 MiB.")
    try:
        rows = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        return _parse_rows(rows)
    except UnicodeError as exc:
        raise ExportError("Save the CSV using UTF-8 encoding.") from exc
    except csv.Error as exc:
        raise ExportError("The CSV contains malformed or oversized fields.") from exc


def _parse_rows(rows: Iterator[list[str]]) -> RunExport:
    headers = next(rows, [])
    if len(headers) > MAX_COLUMNS or len(set(headers)) != len(headers):
        raise ExportError("Use unique CSV headers and at most 128 columns.")
    if not {"run_id", "status", "start_time"}.issubset(headers):
        raise ExportError("Required columns are run_id, status, and start_time.")
    metrics = tuple(sorted(header[8:] for header in headers if header.startswith("metrics.")))
    if not metrics or any(not _is_label(metric) for metric in metrics):
        raise ExportError("Provide at least one valid metrics.<name> column.")

    seen_ids: set[str] = set()
    result: list[Run] = []
    for record, row in enumerate(rows, start=2):
        if not row:
            continue
        if len(result) >= MAX_RUNS:
            raise ExportError(f"An export may include at most {MAX_RUNS:,} runs.")
        if len(row) != len(headers):
            raise ExportError(f"CSV record {record} has the wrong number of fields.")
        try:
            run = _parse_run(dict(zip(headers, row, strict=True)), metrics)
            if run.run_id in seen_ids:
                raise ExportError("Duplicate run_id.")
        except (ValueError, OverflowError) as exc:
            message = exc.args[0] if isinstance(exc, ExportError) else "Invalid run values."
            raise ExportError(f"CSV record {record}. {message}") from None
        seen_ids.add(run.run_id)
        result.append(run)
    return RunExport(metrics=metrics, runs=tuple(result))


def _parse_run(fields: dict[str, str], metrics: tuple[str, ...]) -> Run:
    run_id = fields["run_id"].strip()
    model = (
        fields.get("params.model", "").strip()
        or fields.get("tags.mlflow.runName", "").strip()
        or "Unspecified"
    )
    status = fields["status"].strip()
    if not _is_label(run_id) or not _is_label(model):
        raise ExportError("Run ID and model must be 1 to 160 printable characters.")
    if status not in STATES:
        raise ExportError("Status must be a recognized MLflow run status.")
    try:
        started_at = datetime.fromisoformat(fields["start_time"].strip())
        if started_at.utcoffset() is None:
            raise ValueError
        started_at = started_at.astimezone(UTC)
    except (ValueError, OverflowError) as exc:
        raise ExportError("Start time must be a timezone-aware ISO 8601 timestamp.") from exc

    values = {}
    for metric in metrics:
        value = fields[f"metrics.{metric}"].strip()
        if not value:
            continue
        try:
            number = float(value)
        except ValueError as exc:
            raise ExportError("Metric values must be numeric or blank.") from exc
        if not math.isfinite(number) or abs(number) > 1e100:
            raise ExportError("Metric values must be finite and no larger than 1e100 in magnitude.")
        values[metric] = number
    return Run(run_id, model, status, started_at, values)


def _is_label(value: str) -> bool:
    return bool(value and len(value) <= MAX_TEXT and value.isprintable() and value.strip())


def rank_runs(runs: tuple[Run, ...], metric: str, *, minimize: bool) -> list[Run]:
    candidates = [run for run in runs if metric in run.values]
    direction = 1 if minimize else -1
    return sorted(candidates, key=lambda run: (direction * run.values[metric], run.run_id))


def summarize(ranked: list[Run], metric: str) -> ScoreSummary:
    if not ranked:
        return ScoreSummary(0, None, None)
    values = [run.values[metric] for run in ranked]
    return ScoreSummary(len(ranked), ranked[0], median(values))


def download_csv(runs: list[Run], metric: str) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["run_id", "status", "start_time", "params.model", f"metrics.{metric}"])
    for run in runs:
        writer.writerow(
            [
                _spreadsheet_text(run.run_id),
                run.status,
                run.started_at.isoformat(),
                _spreadsheet_text(run.model),
                run.values[metric],
            ]
        )
    return output.getvalue()


def _spreadsheet_text(value: str) -> str:
    """Prevent spreadsheet apps from evaluating selected user-supplied text as formulas."""
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value
