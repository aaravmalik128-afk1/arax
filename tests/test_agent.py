"""The conversation loop: plain replies, tool rounds, approvals, failures."""

import os

from arax.agent import AraxAgent

ENV = {"NVIDIA_API_KEY": "nvapi-test"}


class Script:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, url, payload, headers, timeout=90):
        self.calls.append(payload)
        reply = self.replies.pop(0) if self.replies else "done"
        return {"choices": [{"message": {"content": reply}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3}}


def agent(tmp_path, script, environ=None, **kwargs):
    kwargs.setdefault("owner_chat_id", 42)  # the chat these tests speak from
    return AraxAgent(home=str(tmp_path), environ=dict(ENV if environ is None else environ),
                     transport=script, **kwargs)


def test_plain_reply(tmp_path):
    script = Script(["Namaste bhai, kya kaam hai?"])
    a = agent(tmp_path, script)
    reply = a.handle_message(42, "hi")
    assert reply == "Namaste bhai, kya kaam hai?"
    kinds = [e["kind"] for e in a.events.tail(10)]
    assert kinds[:2] == ["message.in", "model.call"] or "message.in" in kinds
    assert "message.out" in kinds
    assert len(script.calls) == 1


def test_tool_round_trip(tmp_path):
    script = Script(['{"tool": "now", "args": {}}', "Time mil gaya."])
    a = agent(tmp_path, script)
    reply = a.handle_message(42, "kitne baje hain?")
    assert reply == "Time mil gaya."
    assert len(script.calls) == 2
    kinds = [e["kind"] for e in a.events.tail(20)]
    assert "tool.call" in kinds and "tool.result" in kinds
    second_prompt = script.calls[1]["messages"][-1]["content"]
    assert second_prompt.startswith("TOOL RESULT now:")


def test_gated_tool_returns_a_request_id(tmp_path):
    target = os.path.join(str(tmp_path), "workspace", "notes.txt")
    script = Script(['{"tool": "write_file", "args": {"path": "%s", "content": "hi"}}' % target])
    a = agent(tmp_path, script)
    reply = a.handle_message(42, "notes.txt me hi likho")
    assert "approval" in reply
    request_id = a.gates.pending()[0].id
    assert request_id in reply
    assert not os.path.exists(target)
    result = a.decide(request_id, True)
    assert result["result"]["ok"] is True
    assert open(target, encoding="utf-8").read() == "hi"


def test_denied_request_writes_nothing(tmp_path):
    target = os.path.join(str(tmp_path), "workspace", "notes.txt")
    script = Script(['{"tool": "write_file", "args": {"path": "%s", "content": "hi"}}' % target])
    a = agent(tmp_path, script)
    a.handle_message(42, "likho")
    request_id = a.gates.pending()[0].id
    a.decide(request_id, False)
    assert not os.path.exists(target)
    assert a.gates.get(request_id).status == "denied"


def test_no_provider_says_so(tmp_path):
    script = Script(["never reached"])
    a = agent(tmp_path, script, environ={})
    reply = a.handle_message(42, "hi")
    # No provider: one short human line, never the plumbing and never a made-up answer.
    assert "baat nahi ho rahi" in reply
    assert "HTTP" not in reply and "NVIDIA_API_KEY" not in reply
    assert script.calls == []


def test_owner_chat_filter(tmp_path):
    script = Script(["should not be used"])
    a = agent(tmp_path, script, owner_chat_id=7)
    assert a.handle_message(99, "hi") == "Ye bot private hai."
    assert script.calls == []
    assert a.events.tail(1)[0]["kind"] == "message.refused"


def test_owner_guard_fails_closed_without_a_configured_owner(tmp_path):
    """No owner id and no explicit opt-out: nobody gets answered, not even the first chat."""
    script = Script(["should not be used"])
    a = AraxAgent(home=str(tmp_path), environ=dict(ENV), transport=script)
    assert a.owner_chat_id is None
    assert a.handle_message(42, "hi") == "Ye bot private hai."
    assert script.calls == []
    refused = a.events.tail(1)[0]
    assert refused["kind"] == "message.refused"
    assert refused["reason"] == "no owner chat configured"
    guard = [e for e in a.events.tail(20) if e["kind"] == "owner.guard"][-1]
    assert guard["mode"] == "closed" and guard["owner_configured"] is False


def test_owner_comes_from_the_environment(tmp_path):
    script = Script(["Haan bhai, bolo."])
    a = AraxAgent(home=str(tmp_path), environ=dict(ENV, ARAX_OWNER_CHAT_ID="9105966036"),
                  transport=script)
    assert a.owner_chat_id == 9105966036
    assert a.handle_message(555, "hi") == "Ye bot private hai."
    assert script.calls == []
    assert a.handle_message(9105966036, "hi") == "Haan bhai, bolo."
    assert len(script.calls) == 1


def test_open_guard_needs_the_explicit_flag(tmp_path):
    script = Script(["open mode reply"])
    a = AraxAgent(home=str(tmp_path), environ=dict(ENV, ARAX_ALLOW_ANY_CHAT="1"),
                  transport=script)
    assert a.handle_message(555, "hi") == "open mode reply"
    guard = [e for e in a.events.tail(20) if e["kind"] == "owner.guard"][-1]
    assert guard["mode"] == "open"


def test_status_and_heartbeat(tmp_path):
    script = Script(["ok"])
    a = agent(tmp_path, script)
    status = a.status()
    assert status["audit"]["ok"] is True
    assert status["version"] == "0.1.0"
    assert {p["provider"] for p in status["providers"]} == {"nvidia", "groq", "deepseek"}
    assert "now" in status["tools"]
    ran = a.run_due_jobs()
    assert any(row["schedule"] == "heartbeat" for row in ran)
    assert "heartbeat" in [e["kind"] for e in a.events.tail(10)]


def test_usage_is_recorded(tmp_path):
    script = Script(["theek hai"])
    a = agent(tmp_path, script)
    a.handle_message(42, "hi")
    assert a.usage._data["total"]["calls"] == 1
    assert a.usage._data["total"]["prompt_tokens"] == 7


def test_state_survives_a_restart(tmp_path):
    script = Script(["pehla jawab"])
    a = agent(tmp_path, script)
    a.handle_message(42, "task banao")
    a.toolkit.run("task_add", {"title": "call the bank"})
    again = agent(tmp_path, Script(["dusra jawab"]))
    assert [t.title for t in again.ledger.open_tasks()] == ["call the bank"]
    assert again.audit.verify()[0] is True


def test_follow_up_sees_the_previous_turn(tmp_path):
    script = Script(["Yaad hai, tumne domain renew karne ko kaha tha."])
    a = agent(tmp_path, script)
    a.handle_message(42, "domain renew karna hai")
    a.handle_message(42, "kya karna tha mujhe?")
    sent = script.calls[-1]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
    assert sent[1]["content"] == "domain renew karna hai"
    assert sent[3]["content"] == "kya karna tha mujhe?"
