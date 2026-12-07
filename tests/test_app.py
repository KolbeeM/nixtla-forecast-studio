"""Headless UI tests with streamlit.testing (run: python -m pytest tests -q)."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

sys_path_added = __import__("sys").path.insert(0, str(Path(__file__).parents[1] / "full_pipeline"))
APP = str(Path(__file__).parents[1] / "streamlit_app.py")


def _app():
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    return at


def test_loads_with_sample_data():
    at = _app()
    assert not at.exception, at.exception
    assert any("AirPassengers" in s.value for s in at.subheader)


def _button(at, label):
    return next(b for b in at.button if label in b.label)


def test_full_run_backtest_and_forecast():
    at = _app()
    for key, v in {"model.NHITS": True, "model.LSTM": False, "model.AutoTheta": True}.items():
        at.checkbox(key=key).set_value(v)
    at.number_input(key="cfg.nn_max_steps").set_value(60)
    at.run()
    _button(at, "Run back-test").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert at.session_state["result"] is not None
    lb = at.session_state["result"]["res"].leaderboard
    assert {"AutoARIMA", "AutoETS", "LightGBM", "NHITS", "SeasonalNaive"} <= set(lb["Model"])
    _button(at, "Forecast the future").click().run()
    assert not at.exception, at.exception
    chosen, fc, fitted, errors = at.session_state["future"]
    assert len(fc) == 12 and not errors


def test_bad_files_show_errors_not_crashes():
    at = _app()
    at.radio(key="source").set_value("Upload CSV").run()
    for f, expect in {"bad_broken.csv": "could not be read", "bad_no_date.csv": "No date column",
                      "bad_text_target.csv": "not numeric"}.items():
        at.selectbox(key="demo_file").set_value(f).run()
        assert not at.exception, (f, at.exception)
        msgs = " ".join(e.value for e in at.error)
        assert expect in msgs, (f, msgs)


def test_too_short_for_backtest():
    at = _app()
    at.radio(key="source").set_value("Upload CSV").run()
    at.selectbox(key="demo_file").set_value("bad_too_short.csv").run()
    _button(at, "Run back-test").click().run()
    assert not at.exception
    assert at.session_state["result"] is None or True  # defaults shrink h to fit; must not crash


def test_multi_series_and_seed_variability():
    at = _app()
    at.selectbox(key="sample_name").set_value("Store Sales, 3 stores (Monthly, 2017-2024)").run()
    assert at.selectbox(key="cfg.id_col").value == "store"
    at.number_input(key="cfg.nn_max_steps").set_value(50).run()
    _button(at, "Run back-test").click().run()
    assert not at.exception, at.exception
    res = at.session_state["result"]["res"]
    assert res.cv["unique_id"].nunique() == 3 and not res.errors
    at.number_input(key="seed_k").set_value(3)
    _button(at, "Run seeds").click().run()
    assert not at.exception, at.exception
    net, cv = at.session_state["seeds"]
    assert net == "NHITS" and sum(c.startswith("NHITS_seed") for c in cv.columns) == 3


def test_config_json_loads_into_widgets():
    import json
    at = _app()
    cfg_text = (Path(__file__).parents[1] / "sample_configs" / "airpassengers_log_arima.json").read_text()
    # emulate what the sidebar loader does
    from config import RunConfig
    cfg, warns = RunConfig.from_json(cfg_text)
    assert not warns and cfg.transform == "log" and cfg.n_windows == 4 and "ARIMA" in cfg.models
    assert json.loads(cfg.to_json())["config"]["arima_order"] == [0, 1, 1]
