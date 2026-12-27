"""Event stream: order, persistence, secret scrubbing, summaries."""

from arax.events import EventStream, scrub


def test_append_tail_and_reload(tmp_path):
    path = str(tmp_path / "events.jsonl")
    stream = EventStream(path)
    stream.append("message.in", chat="1", text="hi")
    stream.append("tool.call", tool="now")
    tail = stream.tail(5)
    assert [e["kind"] for e in tail] == ["message.in", "tool.call"]
    assert all(e["id"] and e["ts"] for e in tail)
    again = EventStream(path)
    assert [e["kind"] for e in again.tail(5)] == ["message.in", "tool.call"]


def test_tail_filters_by_kind(tmp_path):
    stream = EventStream(str(tmp_path / "e.jsonl"))
    stream.append("tool.call", tool="now")
    stream.append("message.out", chars=3)
    stream.append("tool.result", tool="now", ok=True)
    assert len(stream.tail(10, kind="tool")) == 2
    assert len(stream.tail(10, kind="message.out")) == 1


def test_secrets_are_scrubbed(tmp_path):
    stream = EventStream(str(tmp_path / "e.jsonl"))
    event = stream.append("model.error", api_key="sk-abcdef123456", token="123456789:AAHfoo_bar-baz1234567890abcd",
                          nested={"password": "hunter2", "note": "keep me"})
    assert event["api_key"] == "***"
    assert event["token"] == "***"
    assert event["nested"]["password"] == "***"
    assert event["nested"]["note"] == "keep me"
    assert "hunter2" not in open(stream.path, encoding="utf-8").read()


def test_scrub_handles_lists_and_plain_values():
    assert scrub(["sk-abcdefghijklmnop", 3]) == ["***", 3]


def test_counts_and_summary(tmp_path):
    stream = EventStream(str(tmp_path / "e.jsonl"))
    stream.append("message.in", chat="1", text="hi")
    stream.append("tool.call", tool="recall")
    stream.append("tool.error", tool="recall", error="boom")
    stream.append("change", what="file.written", path="/tmp/x")
    summary = stream.summary()
    assert summary["counts"]["tool.call"] == 1
    assert summary["last_error"]["kind"] == "tool.error"
    assert summary["tools_used"] == ["recall"]
    assert summary["changes"][-1]["what"] == "file.written"
    assert summary["events_today"] == 4


def test_token_counts_are_kept_but_keys_are_not(tmp_path):
    stream = EventStream(str(tmp_path / "e.jsonl"))
    event = stream.append("model.call", provider="nvidia", prompt_tokens=640,
                          completion_tokens=88, bot_token="123:abc")
    assert event["prompt_tokens"] == 640
    assert event["completion_tokens"] == 88
    assert event["bot_token"] == "***"
