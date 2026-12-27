"""Tool registry: low-risk runs, gated writes, schema validation, money path."""

import os

from arax.agent import AraxAgent
from arax.tools import ToolSpec

ENV = {"NVIDIA_API_KEY": "nvapi-test"}


def agent(tmp_path, **kwargs):
    return AraxAgent(home=str(tmp_path), environ=dict(ENV), **kwargs)


def test_low_risk_tool_runs_without_approval(tmp_path):
    a = agent(tmp_path)
    out = a.toolkit.run("now", {})
    assert out["ok"] is True
    assert "iso" in out["result"]
    assert a.gates.pending() == []


def test_write_needs_approval_then_writes(tmp_path):
    a = agent(tmp_path)
    target = os.path.join(a.home, "workspace", "note.txt")
    out = a.toolkit.run("write_file", {"path": target, "content": "hello"})
    assert out["needs_approval"] is True
    assert not os.path.exists(target)
    assert len(a.gates.pending()) == 1
    a.gates.approve(out["request_id"])
    done = a.toolkit.execute("write_file", {"path": target, "content": "hello"})
    assert done["ok"] is True
    assert open(target, encoding="utf-8").read() == "hello"


def test_write_outside_the_workspace_is_refused(tmp_path):
    a = agent(tmp_path)
    out = a.toolkit.execute("write_file", {"path": "/etc/arax-should-not-exist", "content": "x"})
    assert out["ok"] is False
    assert "stays inside" in out["error"]


def test_unknown_tool_is_reported(tmp_path):
    a = agent(tmp_path)
    out = a.toolkit.run("delete_everything", {})
    assert out["ok"] is False and "unknown tool" in out["error"]
    assert a.events.tail(1)[0]["kind"] == "tool.error"


def test_missing_required_field_fails_validation(tmp_path):
    a = agent(tmp_path)
    out = a.toolkit.run("recall", {})
    assert out["ok"] is False
    assert "missing required field" in out["error"]


def test_shell_is_off_by_default(tmp_path):
    a = agent(tmp_path)
    out = a.toolkit.execute("run_shell", {"command": "echo hi"})
    assert out["ok"] is False
    assert "ARAX_ALLOW_SHELL" in out["error"]


def test_shell_runs_when_enabled(tmp_path):
    a = agent(tmp_path, allow_shell=True)
    out = a.toolkit.execute("run_shell", {"command": "echo arax"})
    assert out["ok"] is True and out["result"]["exit"] == 0
    assert "arax" in out["result"]["stdout"]


def test_an_amount_routes_through_the_money_gate(tmp_path):
    a = agent(tmp_path)
    a.toolkit.register(ToolSpec("buy", "test purchase", lambda amount: {"bought": amount},
                                required=("amount",)))
    out = a.toolkit.run("buy", {"amount": 5})
    assert out["needs_approval"] is True
    request = a.gates.get(out["request_id"])
    assert request.risk.value == "money"
    assert request.amount == 5


def test_prompt_block_marks_gated_tools(tmp_path):
    a = agent(tmp_path)
    block = a.toolkit.prompt_block()
    assert "write_file(path, content)" in block
    assert "needs owner approval" in block
    assert "- now(no arguments)" in block
