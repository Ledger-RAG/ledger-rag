"""Deploy-time settings of the Modal app (docs/VOICE_LIVE_GATES.md)."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from ledger_voice.config import VoiceSettings

MODAL_APP = Path(__file__).resolve().parents[1] / "modal_app.py"


def _modal_app() -> ModuleType:
    spec = importlib.util.spec_from_file_location("voice_modal_app_under_test", MODAL_APP)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_deploy_overrides_use_their_own_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _modal_app()
    monkeypatch.setenv("LEDGER_PROFILE", "dev")
    # ledgerctl overwrites LEDGER_VOICE_* with the profile, so only the deploy prefix counts.
    monkeypatch.setenv("LEDGER_VOICE_ENGINE_URL", "https://ignored.example")
    monkeypatch.setenv("LEDGER_DEPLOY_VOICE_ENGINE_URL", "https://engine.example")
    monkeypatch.setenv("LEDGER_DEPLOY_VOICE_IDLE_TIMEOUT_SECONDS", "960")
    monkeypatch.setenv("LEDGER_DEPLOY_VOICE_STREAM_SECRET", "x" * 40)  # not overridable

    profile = module._profile()

    assert profile["LEDGER_VOICE_ENGINE_URL"] == "https://engine.example"
    assert profile["LEDGER_VOICE_IDLE_TIMEOUT_SECONDS"] == "960"
    assert "LEDGER_VOICE_STREAM_SECRET" not in profile
    assert profile["LEDGER_VOICE_PUBLIC_URL"] == ""  # profile value kept when not overridden


def test_idle_timeout_is_configurable_and_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEDGER_VOICE_IDLE_TIMEOUT_SECONDS", "960")
    assert VoiceSettings().idle_timeout_seconds == 960
    monkeypatch.setenv("LEDGER_VOICE_IDLE_TIMEOUT_SECONDS", "5")
    with pytest.raises(ValueError):
        VoiceSettings()
