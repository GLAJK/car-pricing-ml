"""Tests for the car-pricing-ml command-line interface."""

import json

import pytest

from car_pricing_ml import __version__, cli

PREDICT_ARGS = [
    "predict",
    "--brand", "Nissan",
    "--model", "Sunny",
    "--body-type", "Sedan",
    "--year", "2023",
    "--mileage-km", "40000",
    "--transmission", "Automatic",
    "--fuel-type", "Benzine",
    "--engine-cc", "1500",
    "--condition", "Used - Excellent",
    "--paint-condition", "Fabrika (Original Paint)",
    "--city", "Cairo",
    "--payment-method", "Cash",
]  # fmt: skip

FAKE_RESULT = {
    "estimated_price_egp": 700_000,
    "fair_range_low_egp": 669_000,
    "fair_range_high_egp": 731_000,
}


class _FakePredictor:
    seen: dict | None = None

    def predict(self, car_specs: dict) -> dict[str, int]:
        type(self).seen = car_specs
        return FAKE_RESULT


class _UntrainedPredictor:
    def __init__(self) -> None:
        raise FileNotFoundError("Model artifact not found at 'x'.")


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])
    assert exit_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_command_is_required() -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main([])
    assert exit_info.value.code == 2


def test_predict_requires_every_feature() -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["predict", "--brand", "Nissan"])
    assert exit_info.value.code == 2


def test_predict_rejects_unknown_condition() -> None:
    args = [*PREDICT_ARGS]
    args[args.index("Used - Excellent")] = "Pristine"
    with pytest.raises(SystemExit) as exit_info:
        cli.main(args)
    assert exit_info.value.code == 2


def test_predict_prints_estimate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("car_pricing_ml.predict.CarPricePredictor", _FakePredictor)

    assert cli.main(PREDICT_ARGS) == 0

    out = capsys.readouterr().out
    assert "700,000 EGP" in out
    assert "669,000 - 731,000 EGP" in out
    assert _FakePredictor.seen is not None
    assert _FakePredictor.seen["year"] == 2023
    assert _FakePredictor.seen["engine_cc"] == 1500


def test_predict_json_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("car_pricing_ml.predict.CarPricePredictor", _FakePredictor)

    assert cli.main([*PREDICT_ARGS, "--json"]) == 0

    assert json.loads(capsys.readouterr().out) == FAKE_RESULT


def test_predict_without_trained_model_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("car_pricing_ml.predict.CarPricePredictor", _UntrainedPredictor)

    assert cli.main(PREDICT_ARGS) == 1

    assert "Model artifact not found" in capsys.readouterr().err


def test_app_without_trained_model_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "MODEL_PATH", tmp_path / "missing.joblib")

    assert cli.main(["app"]) == 1

    assert "car-pricing-ml train" in capsys.readouterr().err


def test_app_exits_quietly_on_ctrl_c(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _InterruptedServer:
        waits = 0

        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            type(self).waits += 1
            if type(self).waits == 1:
                raise KeyboardInterrupt  # Ctrl+C while the server is running
            return 0  # the server shut itself down

    model = tmp_path / "model.joblib"
    model.write_bytes(b"")
    monkeypatch.setattr(cli, "MODEL_PATH", model)
    monkeypatch.setattr(cli.subprocess, "Popen", _InterruptedServer)

    assert cli.main(["app"]) == 0

    captured = capsys.readouterr()
    assert "Traceback" not in captured.err


class _RecordingServer:
    env: dict[str, str] | None = None
    cwd = None

    def __init__(self, _command, env=None, cwd=None, **_kwargs) -> None:
        type(self).env = env
        type(self).cwd = cwd

    def wait(self, timeout: float | None = None) -> int:
        return 0


def _launch_app(monkeypatch: pytest.MonkeyPatch, tmp_path, *, wsl: bool) -> dict[str, str]:
    model = tmp_path / "model.joblib"
    model.write_bytes(b"")
    monkeypatch.setattr(cli, "MODEL_PATH", model)
    monkeypatch.setattr(cli, "_is_wsl", lambda: wsl)
    monkeypatch.setattr(cli.subprocess, "Popen", _RecordingServer)
    monkeypatch.delenv("STREAMLIT_SERVER_HEADLESS", raising=False)
    monkeypatch.delenv("STREAMLIT_SERVER_ADDRESS", raising=False)
    assert cli.main(["app"]) == 0
    assert _RecordingServer.env is not None
    return _RecordingServer.env


def test_app_runs_headless_on_wsl(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    env = _launch_app(monkeypatch, tmp_path, wsl=True)
    assert env["STREAMLIT_SERVER_HEADLESS"] == "true"


def test_app_binds_to_localhost_on_wsl(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    env = _launch_app(monkeypatch, tmp_path, wsl=True)
    assert env["STREAMLIT_SERVER_ADDRESS"] == "localhost"


def test_app_opens_browser_elsewhere(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    env = _launch_app(monkeypatch, tmp_path, wsl=False)
    assert "STREAMLIT_SERVER_HEADLESS" not in env
    assert "STREAMLIT_SERVER_ADDRESS" not in env


def test_wsl_setting_respects_user_override(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("STREAMLIT_SERVER_HEADLESS", "false")
    monkeypatch.setenv("STREAMLIT_SERVER_ADDRESS", "0.0.0.0")
    model = tmp_path / "model.joblib"
    model.write_bytes(b"")
    monkeypatch.setattr(cli, "MODEL_PATH", model)
    monkeypatch.setattr(cli, "_is_wsl", lambda: True)
    monkeypatch.setattr(cli.subprocess, "Popen", _RecordingServer)
    assert cli.main(["app"]) == 0
    assert _RecordingServer.env is not None
    assert _RecordingServer.env["STREAMLIT_SERVER_HEADLESS"] == "false"
    assert _RecordingServer.env["STREAMLIT_SERVER_ADDRESS"] == "0.0.0.0"


@pytest.mark.parametrize(
    ("distro", "release", "expected"),
    [
        ("Ubuntu", "6.6.0-generic", True),
        (None, "5.15.167.4-microsoft-standard-WSL2", True),
        (None, "6.6.0-arch1-1", False),
    ],
)
def test_is_wsl_detection(
    monkeypatch: pytest.MonkeyPatch, distro: str | None, release: str, expected: bool
) -> None:
    monkeypatch.delenv("WSL_DISTRO_NAME", raising=False)
    if distro:
        monkeypatch.setenv("WSL_DISTRO_NAME", distro)
    monkeypatch.setattr(cli.platform, "release", lambda: release)
    assert cli._is_wsl() is expected


def test_app_launches_from_project_root(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Streamlit reads .streamlit/config.toml from its working directory."""
    _launch_app(monkeypatch, tmp_path, wsl=False)
    assert _RecordingServer.cwd == cli.ROOT_DIR
