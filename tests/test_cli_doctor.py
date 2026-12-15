from __future__ import annotations

from spec_agent import cli


def test_doctor_cli_passes_workspace_protocol_and_json_flag(tmp_path, monkeypatch):
    observed = {}

    def fake_doctor(workspace, protocol, *, json_output):
        observed.update(workspace=workspace, protocol=protocol, json_output=json_output)
        return 7

    monkeypatch.setattr(cli, "run_doctor", fake_doctor)
    assert cli.main([
        "doctor", "--workspace", str(tmp_path), "--protocol", "anthropic", "--json"
    ]) == 7
    assert observed == {
        "workspace": str(tmp_path),
        "protocol": "anthropic",
        "json_output": True,
    }
