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
