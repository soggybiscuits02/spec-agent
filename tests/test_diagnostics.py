from __future__ import annotations

import json

from spec_agent import diagnostics


def test_diagnostics_are_offline_and_never_echo_api_key(tmp_path, monkeypatch, capsys):
    secret = "not-a-real-secret-value"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    assert diagnostics.run_doctor(tmp_path, "openai", json_output=True) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["network_requests_made"] is False
    assert report["protocol"] == "openai"
    assert all("status" in check and "detail" in check for check in report["checks"])
    assert secret not in json.dumps(report)
    assert next(check for check in report["checks"] if check["name"] == "credential")["detail"] == (
        "OPENAI_API_KEY is configured"
    )


def test_diagnostics_fails_for_missing_workspace(tmp_path, capsys):
    missing = tmp_path / "missing"
    assert diagnostics.run_doctor(missing, "anthropic") == 1
    output = capsys.readouterr().out
    assert "[error] workspace" in output
    assert "No network request was made" in output
