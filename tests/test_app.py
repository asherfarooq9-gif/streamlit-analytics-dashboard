from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "src" / "mlflow_dashboard" / "app.py"


def test_demo_launch_and_filter_rerun():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not app.exception
    assert "Synthetic demo data" in app.info[0].value
    assert app.metric[0].value == "11"
    assert app.metric[2].value == "0.807"

    app.selectbox(key="metric").select("inference_ms")
    app.radio(key="direction").set_value("Lower is better")
    app.multiselect(key="model_filter").select("Gradient boosting")
    app.run()
    assert not app.exception
    assert app.metric[0].value == "4"
    assert app.metric[2].value == "7.1"
    assert app.dataframe[-1].value.iloc[0]["Run"] == "run-0103"

    app.multiselect(key="status_filter").set_value([]).run()
    assert not app.exception
    assert app.metric[0].value == "0"
    assert app.info[-1].value == "No runs match the selected filters."


def test_demo_failed_runs_are_visible_and_unscored_when_selected():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    app.multiselect(key="status_filter").set_value(["FAILED"]).run()
    assert not app.exception
    assert app.metric[0].value == "1"
    assert app.metric[1].value == "0"
    assert "no recorded values" in app.info[-1].value


def test_new_upload_resets_filters_and_uses_stable_leaderboard_columns():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    app.selectbox(key="metric").select("inference_ms")
    app.radio(key="direction").set_value("Lower is better")
    app.multiselect(key="status_filter").set_value(["FAILED"])
    app.multiselect(key="model_filter").set_value(["Gradient boosting"]).run()

    data = (
        b"run_id,status,start_time,params.model,metrics.Rank,metrics.Run\n"
        b"first,FINISHED,2026-04-01T09:00:00Z,Model A,2.4,0.81\n"
        b"second,FINISHED,2026-04-02T09:00:00Z,Model B,1.1,0.9\n"
    )
    app.file_uploader(key="runs_csv").upload("runs.csv", data, "text/csv").run()
    assert not app.exception
    assert app.selectbox(key="metric").value == "Rank"
    assert app.radio(key="direction").value == "Higher is better"
    assert app.multiselect(key="status_filter").value == ["FINISHED"]
    assert app.multiselect(key="model_filter").value == []
    assert app.metric[0].value == "2"
    assert list(app.dataframe[-1].value.columns) == [
        "Rank",
        "Run",
        "Model",
        "Status",
        "Started (UTC)",
        "Score",
    ]
    assert app.dataframe[-1].value["Score"].to_list() == [2.4, 1.1]

    app.selectbox(key="metric").select("Run").run()
    assert not app.exception
    assert app.dataframe[-1].value["Run"].to_list() == ["second", "first"]
    assert app.dataframe[-1].value["Score"].to_list() == [0.9, 0.81]


def test_invalid_upload_removes_prior_results_and_demo_can_return():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    app.file_uploader(key="runs_csv").upload("invalid.csv", b"unknown\nvalue\n", "text/csv").run()
    assert not app.exception
    assert "Required columns" in app.error[0].value
    assert not app.dataframe
    assert not app.metric

    app.file_uploader(key="runs_csv").set_value(None).run()
    assert not app.exception
    assert "Synthetic demo data" in app.info[0].value
    assert app.metric[0].value == "11"
