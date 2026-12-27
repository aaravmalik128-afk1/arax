"""Router: quota ledger, no silent fallback, explicit failures."""

import pytest

from arax.router import (NoProviderError, ProviderError, QuotaLedger, Router,
                         SPECS)

KEYS = {"NVIDIA_API_KEY": "nvapi-test", "GROQ_API_KEY": "gsk-test",
        "DEEPSEEK_API_KEY": "ds-test"}


def transport_ok(calls=None, text="hello"):
    def _call(url, payload, headers, timeout=90):
        if calls is not None:
            calls.append({"url": url, "payload": payload, "headers": headers})
        return {"choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    return _call


def transport_fail(message="http 500"):
    def _call(url, payload, headers, timeout=90):
        raise ProviderError("nvidia", message)
    return _call


def router(tmp_path, **kwargs):
    kwargs.setdefault("environ", dict(KEYS))
    kwargs.setdefault("quota_path", str(tmp_path / "quota.json"))
    return Router(**kwargs)


def test_no_key_names_the_variables(tmp_path):
    r = router(tmp_path, environ={})
    with pytest.raises(NoProviderError) as err:
        r.complete([{"role": "user", "content": "hi"}])
    text = str(err.value)
    assert "NVIDIA_API_KEY" in text and "GROQ_API_KEY" in text and "DEEPSEEK_API_KEY" in text


def test_call_succeeds_and_books_quota(tmp_path):
    calls = []
    r = router(tmp_path, transport=transport_ok(calls))
    completion = r.complete([{"role": "user", "content": "hi"}])
    assert completion.text == "hello"
    assert completion.provider == "nvidia"
    assert completion.model == SPECS["nvidia"].model
    assert completion.fallback_from is None
    used = r.quota.used("nvidia")
    assert used["requests"] == 1 and used["prompt_tokens"] == 10 and used["completion_tokens"] == 5
    assert calls[0]["url"] == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert calls[0]["headers"]["Authorization"] == "Bearer nvapi-test"


def test_daily_quota_blocks_before_the_call(tmp_path):
    calls = []
    r = router(tmp_path, transport=transport_ok(calls), limits={"nvidia": 1})
    r.complete([{"role": "user", "content": "one"}])
    with pytest.raises(ProviderError) as err:
        r.complete([{"role": "user", "content": "two"}])
    assert "quota" in str(err.value)
    assert len(calls) == 1  # the second call never reached the provider


def test_no_silent_fallback_by_default(tmp_path):
    seen = []

    def fail(url, payload, headers, timeout=90):
        seen.append("nvidia")
        raise ProviderError("nvidia", "http 500")

    def groq(url, payload, headers, timeout=90):
        seen.append("groq")
        return {"choices": [{"message": {"content": "from groq"}}]}

    def route(url, payload, headers, timeout=90):
        return fail(url, payload, headers) if "nvidia" in url else groq(url, payload, headers)

    r = router(tmp_path, transport=route)
    with pytest.raises(ProviderError) as err:
        r.complete([{"role": "user", "content": "hi"}])
    assert "fallback is off" in str(err.value)
    assert seen == ["nvidia"]  # groq was never asked


def test_fallback_when_enabled_is_recorded(tmp_path):
    events = []

    def route(url, payload, headers, timeout=90):
        if "nvidia" in url:
            raise ProviderError("nvidia", "http 500")
        return {"choices": [{"message": {"content": "from groq"}}]}

    r = router(tmp_path, transport=route, allow_fallback=True,
               on_event=lambda kind, **fields: events.append((kind, fields)))
    completion = r.complete([{"role": "user", "content": "hi"}])
    assert completion.provider == "groq"
    assert completion.fallback_from == "nvidia"
    kinds = [k for k, _ in events]
    assert "model.error" in kinds and "router.fallback" in kinds
    assert [c["ok"] for c in completion.attempts] == [False, True]


def test_empty_answer_is_an_error(tmp_path):
    r = router(tmp_path, transport=transport_ok(text="   "))
    with pytest.raises(ProviderError) as err:
        r.complete([{"role": "user", "content": "hi"}])
    assert "empty answer" in str(err.value)


def test_unknown_provider_and_provider_without_key(tmp_path):
    r = router(tmp_path, transport=transport_ok())
    with pytest.raises(NoProviderError):
        r.complete([{"role": "user", "content": "hi"}], provider="openai")
    r2 = router(tmp_path, environ={"GROQ_API_KEY": "gsk-test"}, transport=transport_ok())
    with pytest.raises(NoProviderError) as err:
        r2.complete([{"role": "user", "content": "hi"}], provider="nvidia")
    assert "NVIDIA_API_KEY" in str(err.value)


def test_quota_ledger_persists(tmp_path):
    path = str(tmp_path / "q.json")
    led = QuotaLedger(path, limits={"nvidia": 5})
    led.record("nvidia", 100, 20)
    again = QuotaLedger(path, limits={"nvidia": 5})
    assert again.used("nvidia")["requests"] == 1
    assert again.remaining("nvidia") == 4


def test_status_lists_every_provider(tmp_path):
    r = router(tmp_path, environ={"NVIDIA_API_KEY": "x"})
    rows = {row["provider"]: row for row in r.status()}
    assert set(rows) == {"nvidia", "groq", "deepseek"}
    assert rows["nvidia"]["key_set"] is True
    assert rows["groq"]["key_set"] is False
    assert rows["groq"]["remaining"] == 200
