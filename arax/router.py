"""Model router: the one place that decides which free provider answers a turn.

Three OpenAI-compatible providers, each with its own free key:

    nvidia    NVIDIA_API_KEY    integrate.api.nvidia.com
    groq      GROQ_API_KEY      api.groq.com
    deepseek  DEEPSEEK_API_KEY  api.deepseek.com

Keys are read from the environment at start time and never stored in the repo.
Every call is booked in a quota ledger (per provider, per day). A provider that
fails, or has used up its daily quota, raises. The router does not answer from
another provider unless ARAX_ALLOW_FALLBACK=1, and then every switch is recorded
as a router.fallback event and named on the completion. Nothing is ever answered
by a substitute model or a canned reply without saying so.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    base_url: str
    env_key: str
    model: str


SPECS: dict[str, ProviderSpec] = {
    "nvidia": ProviderSpec("nvidia", "https://integrate.api.nvidia.com/v1",
                           "NVIDIA_API_KEY", "nvidia/nemotron-3.5-lightning-30b-a3b"),
    "groq": ProviderSpec("groq", "https://api.groq.com/openai/v1",
                         "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "deepseek": ProviderSpec("deepseek", "https://api.deepseek.com/v1",
                             "DEEPSEEK_API_KEY", "deepseek-chat"),
}
DEFAULT_ORDER = ("nvidia", "groq", "deepseek")
# Models that think before they answer: their hidden reasoning eats the token budget.
THINKING_MODELS = ("nemotron", "qwen", "deepseek-r1", "reasoning")
DEFAULT_DAILY_REQUESTS = 200


class RouterError(RuntimeError):
    """Base class for every routing failure."""


class NoProviderError(RouterError):
    """No usable key: nothing can answer until the user adds one."""


class ProviderError(RouterError):
    """A provider was tried and failed (HTTP error, timeout, bad payload)."""

    def __init__(self, provider: str, message: str):
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.message = message


class QuotaExceeded(RouterError):
    """The provider's daily quota in the ledger is used up."""

    def __init__(self, provider: str, used: int, limit: int):
        super().__init__(f"{provider}: daily quota used up ({used}/{limit} requests today)")
        self.provider = provider
        self.used = used
        self.limit = limit


@dataclass
class Completion:
    text: str
    provider: str
    model: str
    attempts: list[dict[str, Any]] = field(default_factory=list)
    fallback_from: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text, "provider": self.provider, "model": self.model,
            "attempts": self.attempts, "fallback_from": self.fallback_from,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
        }


def _today() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d")


class QuotaLedger:
    """Per-provider, per-day request and token counts, persisted to JSON."""

    def __init__(self, path: str, limits: dict[str, int] | None = None,
                 default_limit: int = DEFAULT_DAILY_REQUESTS):
        self.path = path
        self.limits = dict(limits or {})
        self.default_limit = default_limit
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {"days": {}}
        self._load()

    def _load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and isinstance(data.get("days"), dict):
                self._data = data
        except (OSError, ValueError):
            pass

    def _save(self) -> None:
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self._data, fh, indent=1, sort_keys=True)
        os.replace(tmp, self.path)

    @staticmethod
    def _blank() -> dict[str, int]:
        return {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def limit(self, provider: str) -> int:
        return int(self.limits.get(provider, self.default_limit))

    def used(self, provider: str, day: str | None = None) -> dict[str, int]:
        with self._lock:
            day_data = self._data["days"].get(day or _today(), {})
            return dict(day_data.get(provider, self._blank()))

    def remaining(self, provider: str) -> int:
        return max(self.limit(provider) - self.used(provider)["requests"], 0)

    def check(self, provider: str) -> None:
        used = self.used(provider)["requests"]
        limit = self.limit(provider)
        if used >= limit:
            raise QuotaExceeded(provider, used, limit)

    def record(self, provider: str, prompt_tokens: int = 0, completion_tokens: int = 0) -> dict[str, int]:
        with self._lock:
            days = self._data.setdefault("days", {})
            bucket = days.setdefault(_today(), {}).setdefault(provider, self._blank())
            bucket["requests"] += 1
            bucket["prompt_tokens"] += max(0, int(prompt_tokens or 0))
            bucket["completion_tokens"] += max(0, int(completion_tokens or 0))
            # keep 30 days
            cutoff = (datetime.datetime.now() - datetime.timedelta(days=30)).strftime("%Y-%m-%d")
            self._data["days"] = {d: v for d, v in days.items() if d >= cutoff}
            self._save()
            return dict(bucket)

    def snapshot(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in SPECS:
            out[name] = {"used": self.used(name), "limit": self.limit(name), "remaining": self.remaining(name)}
        return out


def _default_transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json",
                 "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
                 **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:300]
        raise ProviderError("http", f"HTTP {exc.code}: {body}") from exc
    except Exception as exc:  # noqa: BLE001 - network failures are expected and reported
        raise ProviderError("http", f"request failed: {exc}") from exc


class Router:
    """Chooses a provider, enforces quota, and reports every attempt it made."""

    def __init__(self, order: list[str] | None = None, environ: dict[str, str] | None = None,
                 quota_path: str | None = None, allow_fallback: bool = False,
                 transport: Callable[..., dict[str, Any]] | None = None,
                 on_event: Callable[..., Any] | None = None,
                 limits: dict[str, int] | None = None, timeout: float = 90.0,
                 model_overrides: dict[str, str] | None = None):
        self.environ = environ if environ is not None else os.environ
        raw_order = order or [p.strip() for p in (self.environ.get("ARAX_PROVIDER_ORDER") or "").split(",") if p.strip()]
        self.order = [p for p in (raw_order or list(DEFAULT_ORDER)) if p in SPECS]
        self.allow_fallback = allow_fallback
        self._parked_path = os.path.join(os.path.dirname(os.path.abspath(quota_path)), "keys_parked.json")
        self._parked: dict[str, float] = {}
        self._load_parked()
        self.quota = QuotaLedger(quota_path or "arax_quota.json", limits=limits)
        self.transport = transport or _default_transport
        self.on_event = on_event
        self.timeout = timeout
        self.model_overrides = dict(model_overrides or {})

    def _emit(self, kind: str, **fields: Any) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(kind, **fields)
        except Exception:  # noqa: BLE001 - logging must never break a model call
            pass

    def keys(self, provider: str) -> list[str]:
        """Every key for a provider: KEY="k1,k2,k3" (comma, semicolon or space separated)."""
        raw = self.environ.get(SPECS[provider].env_key) or ""
        found: list[str] = []
        for part in re.split(r"[,\s;]+", raw):
            part = part.strip()
            if part and part not in found:
                found.append(part)
        return found

    def key(self, provider: str) -> str:
        keys = self.keys(provider)
        return keys[0] if keys else ""

    def _fingerprint(self, key: str) -> str:
        return hashlib.sha256((key or "").encode()).hexdigest()[:10]

    def parked_until(self, provider: str, key: str) -> float:
        return float(self._parked.get(f"{provider}:{self._fingerprint(key)}", 0))

    def park(self, provider: str, key: str, seconds: float) -> None:
        self._parked[f"{provider}:{self._fingerprint(key)}"] = time.time() + seconds
        self._save_parked()

    def _load_parked(self) -> None:
        try:
            with open(self._parked_path, "r", encoding="utf-8") as fh:
                self._parked = {str(k): float(v) for k, v in json.load(fh).items()}
        except (OSError, ValueError):
            self._parked = {}

    def _save_parked(self) -> None:
        try:
            with open(self._parked_path, "w", encoding="utf-8") as fh:
                json.dump(self._parked, fh)
        except OSError:
            pass

    def key_status(self) -> dict[str, Any]:
        """How many keys each provider has, and how many are parked right now."""
        now = time.time()
        out: dict[str, Any] = {}
        for name in SPECS:
            keys = self.keys(name)
            parked = [k for k in keys if self.parked_until(name, k) > now]
            out[name] = {"keys": len(keys), "parked": len(parked), "in_rotation": len(keys) - len(parked)}
        return out

    def model(self, provider: str) -> str:
        return self.model_overrides.get(provider) or SPECS[provider].model

    def configured(self) -> list[str]:
        return [name for name in self.order if self.key(name)]

    def missing_keys(self) -> list[str]:
        return [SPECS[name].env_key for name in self.order if not self.key(name)]

    def status(self) -> list[dict[str, Any]]:
        rows = []
        for name in self.order:
            used = self.quota.used(name)
            rows.append({
                "provider": name,
                "model": self.model(name),
                "key_set": bool(self.key(name)),
                "env_key": SPECS[name].env_key,
                "requests_today": used["requests"],
                "daily_limit": self.quota.limit(name),
                "remaining": self.quota.remaining(name),
            })
        return rows

    def complete(self, messages: list[dict[str, str]], provider: str | None = None,
                 temperature: float = 0.6, max_tokens: int = 1024) -> Completion:
        if provider is not None and provider not in SPECS:
            raise NoProviderError(f"unknown provider {provider!r}; known providers: {', '.join(SPECS)}")
        available = self.configured()
        if not available:
            raise NoProviderError(
                "no model provider configured: set one of "
                + ", ".join(SPECS[n].env_key for n in self.order)
                + " in .env (see .env.example)"
            )
        start = provider or available[0]
        if provider and not self.key(provider):
            raise NoProviderError(
                f"provider {provider!r} has no key: set {SPECS[provider].env_key} in .env"
            )
        chain = [start]
        if self.allow_fallback:
            chain += [n for n in available if n != start]

        attempts: list[dict[str, Any]] = []
        last_error: RouterError | None = None
        for index, name in enumerate(chain):
            spec = SPECS[name]
            try:
                self.quota.check(name)
            except QuotaExceeded as exc:
                attempts.append({"provider": name, "ok": False, "error": str(exc)})
                last_error = exc
                self._emit("model.error", provider=name, error=str(exc))
                continue
            try:
                text, usage = self._attempt(name, messages, temperature, max_tokens)
            except RouterError as exc:
                attempts.append({"provider": name, "ok": False, "error": str(exc)})
                last_error = exc
                self._emit("model.error", provider=name, error=str(exc))
                if index + 1 < len(chain):
                    self._emit("router.fallback", provider=name, to=chain[index + 1], reason=str(exc))
                continue
            attempts.append({"provider": name, "ok": True})
            return Completion(
                text=text, provider=name, model=self.model(name), attempts=attempts,
                fallback_from=(chain[0] if index > 0 else None),
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
            )

        tried = ", ".join(a["provider"] for a in attempts)
        detail = last_error.message if isinstance(last_error, ProviderError) else str(last_error)
        if len(chain) == 1 and not self.allow_fallback:
            raise ProviderError(start, f"{detail} (fallback is off: set ARAX_ALLOW_FALLBACK=1 to allow it)")
        raise RouterError(f"every provider failed ({tried}): {detail}")

    def _attempt(self, provider: str, messages: list[dict[str, str]], temperature: float,
                 max_tokens: int) -> tuple[str, dict[str, int]]:
        """Try each key in turn; a throttled or rejected key is parked, the next one is used."""
        keys = self.keys(provider)
        if not keys:
            raise ProviderError(provider, "no key set")
        last: ProviderError | None = None
        now = time.time()
        for index, key in enumerate(keys):
            if self.parked_until(provider, key) > now:
                continue
            try:
                return self._attempt_with_key(provider, key, messages, temperature, max_tokens)
            except ProviderError as exc:
                message = exc.message or ""
                if "429" in message or "Too Many Requests" in message:
                    self.park(provider, key, 900)
                    self._emit("key.parked", provider=provider, key_index=index, reason="throttled", seconds=900)
                    last = exc
                    continue
                if "401" in message or "403" in message:
                    self.park(provider, key, 86400)
                    self._emit("key.parked", provider=provider, key_index=index, reason="rejected", seconds=86400)
                    last = exc
                    continue
                raise ProviderError(provider, message) from exc
        if last is not None:
            raise ProviderError(provider, f"every key is parked or throttled ({last.message[:120]})")
        raise ProviderError(provider, "every key is parked right now")

    def _attempt_with_key(self, provider: str, key: str, messages: list[dict[str, str]],
                          temperature: float, max_tokens: int) -> tuple[str, dict[str, int]]:
        spec = SPECS[provider]
        model = self.model(provider)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if provider == "nvidia" and any(hint in model.lower() for hint in THINKING_MODELS):
            # reasoning models burn the budget on hidden thinking; ask for the answer only.
            # This flag is an NVIDIA/vLLM extension: Groq and DeepSeek reject the field.
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {"Authorization": f"Bearer {key}"}
        url = spec.base_url.rstrip("/") + "/chat/completions"

        content = ""
        body: dict[str, Any] = {}
        for attempt in range(2):
            try:
                body = self.transport(url, payload, headers, self.timeout)
            except ProviderError as exc:
                raise ProviderError(provider, exc.message) from exc
            except TypeError:
                # a two-argument transport (url, payload) from a test or another tool
                body = self.transport(url, payload)
            except Exception as exc:  # noqa: BLE001 - reported as a provider failure
                raise ProviderError(provider, f"request failed: {exc}") from exc
            try:
                content = (body["choices"][0]["message"].get("content") or "").strip()
            except (KeyError, IndexError, TypeError, AttributeError) as exc:
                raise ProviderError(provider, f"unexpected response shape: {str(body)[:200]}") from exc
            if content:
                break
            if attempt == 0:
                # only reasoning came back: retry once with room to answer
                payload["max_tokens"] = max(max_tokens * 3, 512)
        if not content:
            raise ProviderError(provider, "empty answer from the model (it may have spent the budget thinking)")
        usage = body.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        if not prompt_tokens:
            prompt_tokens = sum(len(str(m.get("content") or "")) for m in messages) // 4
        if not completion_tokens:
            completion_tokens = len(content) // 4
        self.quota.record(provider, prompt_tokens, completion_tokens)
        return content, {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
