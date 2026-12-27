"""Telegram channel: parsing, replies, failures, backlog skip."""

import pytest

from arax.telegram import TelegramBot, TelegramError


class FakeAPI:
    def __init__(self, updates=None, ok=True):
        self.updates = updates or []
        self.ok = ok
        self.sent = []
        self.calls = []

    def __call__(self, url, payload):
        method = url.rsplit("/", 1)[-1]
        self.calls.append((method, payload))
        if not self.ok:
            return {"ok": False, "description": "Unauthorized"}
        if method == "getUpdates":
            return {"ok": True, "result": self.updates}
        if method == "sendMessage":
            self.sent.append(payload)
            return {"ok": True, "result": {"message_id": 1}}
        return {"ok": True, "result": {}}


def test_extract_messages_keeps_text_only():
    updates = [
        {"update_id": 1, "message": {"chat": {"id": 5}, "text": "hi", "message_id": 9}},
        {"update_id": 2, "message": {"chat": {"id": 5}, "photo": [{"file_id": "x"}]}},
        {"update_id": 3, "message": {"chat": {"id": 6}, "caption": "photo ka caption", "message_id": 11}},
    ]
    out = TelegramBot.extract_messages(updates)
    assert [m["text"] for m in out] == ["hi", "photo ka caption"]
    assert out[0] == {"chat_id": 5, "text": "hi", "update_id": 1, "message_id": 9}


def test_handle_one_sends_the_reply():
    api = FakeAPI()
    bot = TelegramBot("123:abc", transport=api)
    reply = bot.handle_one(7, "hi", 55, lambda chat, text: f"echo {text}")
    assert reply == "echo hi"
    assert api.sent and api.sent[0]["chat_id"] == 7
    assert api.sent[0]["text"] == "echo hi"
    assert api.sent[0]["reply_to_message_id"] == 55


def test_handler_crash_is_recorded_and_answered_safely():
    api = FakeAPI()
    events = []

    class Events:
        def append(self, kind, **fields):
            events.append((kind, fields))

    bot = TelegramBot("123:abc", transport=api, events=Events())

    def boom(chat, text):
        raise RuntimeError("model down")

    reply = bot.handle_one(7, "hi", 1, boom)
    assert reply == ""
    assert api.sent == []
    assert any(kind == "telegram.handler_error" for kind, _ in events)


def test_skip_backlog_moves_past_the_last_update():
    api = FakeAPI(updates=[{"update_id": 40, "message": {}}, {"update_id": 44, "message": {}}])
    bot = TelegramBot("123:abc", transport=api)
    assert bot.skip_backlog() == 45


def test_api_error_raises():
    bot = TelegramBot("123:abc", transport=FakeAPI(ok=False))
    with pytest.raises(TelegramError) as err:
        bot.poll()
    assert "Unauthorized" in str(err.value)


def test_missing_token_is_a_clear_error():
    with pytest.raises(TelegramError) as err:
        TelegramBot("")
    assert "ARAX_TELEGRAM_TOKEN" in str(err.value)
