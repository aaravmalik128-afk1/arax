"""The CLI: every command runs and prints something usable."""

import json

from arax.cli import main


def run(capsys, *args):
    code = main(list(args))
    out = capsys.readouterr().out
    return code, out


def test_status_prints_json(tmp_path, capsys):
    code, out = run(capsys, "--home", str(tmp_path), "status")
    payload = json.loads(out)
    assert code == 0
    assert payload["version"] == "0.1.0"
    assert payload["audit"]["ok"] is True


def test_task_add_then_list(tmp_path, capsys):
    code, out = run(capsys, "--home", str(tmp_path), "task", "add", "renew the domain")
    filed = json.loads(out)
    assert code == 0 and filed["filed"]
    code, out = run(capsys, "--home", str(tmp_path), "task", "list")
    rows = json.loads(out)
    assert [r["title"] for r in rows] == ["renew the domain"]


def test_observe_shows_the_stream(tmp_path, capsys):
    run(capsys, "--home", str(tmp_path), "status")
    code, out = run(capsys, "--home", str(tmp_path), "observe", "--limit", "5")
    rows = json.loads(out)
    assert code == 0
    assert any(r["kind"] == "agent.start" for r in rows)


def test_doctor_reports_missing_keys(tmp_path, capsys, monkeypatch):
    for name in ("NVIDIA_API_KEY", "GROQ_API_KEY", "DEEPSEEK_API_KEY", "ARAX_TELEGRAM_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    code, out = run(capsys, "--home", str(tmp_path), "doctor")
    payload = json.loads(out)
    assert code == 0
    assert "NVIDIA_API_KEY" in payload["keys_missing"]
    assert payload["writable"] is True


def test_ask_and_deny_round_trip(tmp_path, capsys):
    code, out = run(capsys, "--home", str(tmp_path), "ask", "write_file", "path=/tmp/x", "content=hi")
    request = json.loads(out)
    assert request["status"] == "pending"
    code, out = run(capsys, "--home", str(tmp_path), "deny", request["id"])
    assert json.loads(out)["denied"] == request["id"]


def test_models_command(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    code, out = run(capsys, "--home", str(tmp_path), "models")
    payload = json.loads(out)
    assert code == 0
    assert {p["provider"] for p in payload["providers"]} == {"nvidia", "groq", "deepseek"}
    assert payload["fallback_allowed"] is False
