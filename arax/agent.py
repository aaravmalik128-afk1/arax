"""Arax itself: one object that wires the ledger, gates, router, tools and channels together.

Everything it does lands in two places: the hash-chained audit log (what was
approved and done) and the event stream (what it was doing, step by step).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any

from . import __version__
from .core.audit import AuditLog
from .core.connectors import Connectors
from .core.gates import Gate
from .core.ledger import Ledger
from .core.memory import Memory
from .core.schedules import Scheduler
from .core.usage import UsageTracker
from .core.vault import EgressGuard
from .env import env_bool, env_float, env_int, env_str, load_env_file
from .events import EventStream
from .router import Router, RouterError
from .telegram import TelegramBot
from .tools import ToolKit

MAX_TOOL_STEPS = 3

SYSTEM_PROMPT = """You are Arax, {owner}'s personal agent. You run on his own machine, on free model APIs.
Today is {today}. The owner writes in Hinglish; answer in the same language and tone he uses, short and direct.

You can use one tool per turn. To use a tool, reply with only this JSON and nothing else:
{{"tool": "<name>", "args": {{...}}}}

Tools:
{tools}

Rules:
- Never invent a tool result. If a tool fails, say what failed.
- Anything that writes, sends or spends needs the owner's approval; if a tool comes back with
  needs_approval, tell him the request id instead of trying again.
- If no tool is needed, reply in plain text.
"""

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def parse_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """Find a {"tool": ..., "args": {...}} call in a model reply, if there is one."""
    if not text:
        return None
    cleaned = _FENCE.sub("", text.strip())
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        for index in range(start, len(cleaned)):
            char = cleaned[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    chunk = cleaned[start:index + 1]
                    try:
                        obj = json.loads(chunk)
                    except ValueError:
                        break
                    if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                        args = obj.get("args") or {}
                        return obj["tool"], args if isinstance(args, dict) else {}
                    break
        start = cleaned.find("{", start + 1)
    return None


class AraxAgent:
    def __init__(self, home: str | None = None, environ: dict[str, str] | None = None,
                 transport: Any = None, allow_shell: bool | None = None,
                 owner_chat_id: int | None = None):
        self.environ = environ if environ is not None else os.environ
        load_env_file(os.path.join(self.environ.get("ARAX_ENV_FILE", ".env")), self.environ)
        self.home = os.path.abspath(os.path.expanduser(home or env_str(self.environ, "ARAX_HOME", "~/.arax")))
        os.makedirs(self.home, exist_ok=True)
        os.makedirs(os.path.join(self.home, "workspace"), exist_ok=True)

        def state(name: str) -> str:
            return os.path.join(self.home, name)

        self.events = EventStream(state("events.jsonl"))
        self.audit = AuditLog(state("audit.jsonl"))
        self.ledger = Ledger(state("ledger.json"))
        self.memory = Memory(state("memory.json"))
        self.gates = Gate(self.audit,
                          spend_limit=env_float(self.environ, "ARAX_SPEND_LIMIT", 0.0),
                          store_path=state("gates.json"))
        self.scheduler = Scheduler(store_path=state("schedules.json"), audit=self.audit)
        self.connectors = Connectors(self.audit, store_path=state("connectors.json"))
        self.usage = UsageTracker(state("usage.json"))
        self.egress = EgressGuard(state("egress.json"))
        self.router = Router(
            environ=self.environ,
            quota_path=state("quota.json"),
            allow_fallback=env_bool(self.environ, "ARAX_ALLOW_FALLBACK", False),
            transport=transport,
            on_event=self.events.append,
            limits={
                name: env_int(self.environ, f"ARAX_QUOTA_{name.upper()}", 200)
                for name in ("nvidia", "groq", "deepseek")
            },
            model_overrides={
                name: self.environ[f"ARAX_MODEL_{name.upper()}"]
                for name in ("nvidia", "groq", "deepseek")
                if self.environ.get(f"ARAX_MODEL_{name.upper()}")
            },
        )
        self.allow_shell = env_bool(self.environ, "ARAX_ALLOW_SHELL", False) if allow_shell is None else allow_shell
        self.toolkit = ToolKit(
            connectors=self.connectors, gates=self.gates, events=self.events, audit=self.audit,
            ledger=self.ledger, memory=self.memory, scheduler=self.scheduler,
            egress=self.egress, home=self.home, allow_shell=self.allow_shell,
        )
        self.owner_chat_id = owner_chat_id if owner_chat_id is not None else (
            env_int(self.environ, "ARAX_OWNER_CHAT_ID", 0) or None)
        self.owner_name = env_str(self.environ, "ARAX_OWNER_NAME", "the owner")
        self.max_tokens = env_int(self.environ, "ARAX_MAX_TOKENS", 900)
        self.history_limit = env_int(self.environ, "ARAX_HISTORY_MESSAGES", 8)
        self._history: dict[str, list[dict[str, str]]] = {}

        self.scheduler.register("heartbeat", self._heartbeat)
        self.scheduler.register("memory_purge", self._purge_memory)
        if not self.scheduler.list_all():
            self.scheduler.every("heartbeat", 3600, "heartbeat")
            self.scheduler.every("memory_purge", 86400, "memory_purge")
        self.events.append("agent.start", home=self.home, version=__version__)
        self.audit.record("agent.start", {"home": self.home, "version": __version__})

    # ---- the conversation loop ------------------------------------------
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(
            owner=self.owner_name,
            today=time.strftime("%A, %d %B %Y"),
            tools=self.toolkit.prompt_block(),
        )

    def handle_message(self, chat_id: int, text: str) -> str:
        """One user message in, one reply out. Tool calls are executed in between."""
        text = (text or "").strip()
        if not text:
            return ""
        if self.owner_chat_id is not None and int(chat_id) != int(self.owner_chat_id):
            self.events.append("message.refused", chat=str(chat_id), reason="not the owner chat")
            self.audit.record("message.refused", {"chat": str(chat_id)})
            return "Ye bot private hai."
        self.events.append("message.in", chat=str(chat_id), text=text[:600])
        messages: list[dict[str, str]] = [{"role": "system", "content": self.system_prompt()}]
        messages += self._history.get(str(chat_id), [])
        messages.append({"role": "user", "content": text})
        for step in range(1, MAX_TOOL_STEPS + 1):
            try:
                completion = self.router.complete(messages, max_tokens=self.max_tokens)
            except RouterError as exc:
                self.events.append("model.error", error=str(exc), step=step)
                return f"Model se baat nahi ho payi: {exc}"
            self.events.append("model.call", provider=completion.provider, model=completion.model,
                               step=step, fallback_from=completion.fallback_from,
                               prompt_tokens=completion.prompt_tokens,
                               completion_tokens=completion.completion_tokens)
            self.usage.record(completion.prompt_tokens, completion.completion_tokens)
            call = parse_tool_call(completion.text)
            if call is None:
                reply = completion.text.strip()
                self._remember_turn(str(chat_id), text, reply)
                self.events.append("message.out", chat=str(chat_id), chars=len(reply))
                return reply
            name, args = call
            outcome = self.toolkit.run(name, args)
            if outcome.get("needs_approval"):
                reply = (f"{name} ke liye approval chahiye. Request id: {outcome['request_id']}. "
                         f"Approve karne ke liye: arax approve {outcome['request_id']}")
                self.events.append("message.out", chat=str(chat_id), chars=len(reply), needs_approval=True)
                return reply
            messages.append({"role": "assistant", "content": completion.text})
            messages.append({
                "role": "user",
                "content": "TOOL RESULT " + name + ": " + json.dumps(outcome, ensure_ascii=False, default=str)[:2000],
            })
        reply = "Tool steps khatam ho gaye, final answer nahi aaya. Chhota karke dobara poochho."
        self.events.append("message.out", chat=str(chat_id), chars=len(reply), stopped="step_limit")
        return reply

    def _remember_turn(self, chat: str, user_text: str, reply: str) -> None:
        """Keep the last few turns per chat so a follow-up has something to refer to."""
        turns = self._history.setdefault(chat, [])
        turns.append({"role": "user", "content": user_text[:1500]})
        turns.append({"role": "assistant", "content": reply[:1500]})
        if len(turns) > self.history_limit:
            self._history[chat] = turns[-self.history_limit:]

    # ---- approvals -------------------------------------------------------
    def ask(self, action: str, detail: dict[str, Any] | None = None,
            amount: float | None = None) -> dict[str, Any]:
        request = self.gates.check(action, detail=detail or {}, amount=amount)
        self.events.append("gate.ask", action=action, request_id=request.id, status=request.status)
        return request.to_dict()

    def decide(self, request_id: str, approve: bool) -> dict[str, Any]:
        request = self.gates.get(request_id)
        if approve:
            self.gates.approve(request_id)
            self.events.append("gate.decision", request_id=request_id, action=request.action,
                               decision="approved")
            result = self.toolkit.execute(request.action, request.detail)
            return {"approved": request_id, "result": result}
        self.gates.deny(request_id)
        self.events.append("gate.decision", request_id=request_id, action=request.action,
                           decision="denied")
        return {"denied": request_id}

    # ---- scheduled work --------------------------------------------------
    def _heartbeat(self, payload: dict[str, Any]) -> None:
        self.events.append("heartbeat", tasks=len(self.ledger.open_tasks()),
                           pending=len(self.gates.pending()))
        self.audit.record("heartbeat", {})

    def _purge_memory(self, payload: dict[str, Any]) -> None:
        removed = self.memory.purge_expired()
        self.events.append("change", what="memory.purged", removed=removed)

    def run_due_jobs(self) -> list[dict[str, Any]]:
        results = self.scheduler.tick()
        for row in results:
            kind = "schedule.ran" if row.get("ok") else "schedule.failed"
            self.events.append(kind, **row)
        return results

    # ---- observation -----------------------------------------------------
    def status(self) -> dict[str, Any]:
        ok, bad = self.audit.verify()
        return {
            "version": __version__,
            "home": self.home,
            "now": time.time(),
            "tasks": self.ledger.counts(),
            "open_tasks": [t.summary() for t in self.ledger.open_tasks()][:20],
            "schedules": self.scheduler.list_all(),
            "pending_approvals": [r.to_dict() for r in self.gates.pending()],
            "spend": {"today": self.gates.spent_today(),
                      "limit": self.gates.spend_limit,
                      "remaining": self.gates.spend_remaining()},
            "providers": self.router.status(),
            "quota": self.router.quota.snapshot(),
            "tools": [spec.name for spec in self.toolkit.specs()],
            "memory": self.memory.stats(),
            "audit": {"ok": ok, "first_bad_seq": bad, **self.audit.stats()},
            "events": self.events.summary(),
        }

    def observe(self, limit: int = 40, kind: str | None = None) -> list[dict[str, Any]]:
        return self.events.tail(limit, kind=kind)

    # ---- run -------------------------------------------------------------
    def start_telegram(self, token: str | None = None) -> TelegramBot:
        bot = TelegramBot(token or env_str(self.environ, "ARAX_TELEGRAM_TOKEN"), audit=self.audit,
                          events=self.events)
        self.events.append("agent.start", channel="telegram", bot=str(bot.get_me().get("username", "")))
        bot.run_forever(self.handle_message)
        return bot

    def serve_forever(self, channel: str = "telegram") -> None:
        """Scheduler in a background thread, then the chosen channel in the foreground."""
        threading.Thread(target=self.scheduler.start, daemon=True).start()
        if channel != "telegram":
            raise SystemExit(f"unknown channel: {channel}")
        self.start_telegram()
