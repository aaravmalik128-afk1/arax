"""Arax itself: one object that wires the ledger, gates, router, tools and channels together.

Everything it does lands in two places: the hash-chained audit log (what was
approved and done) and the event stream (what it was doing, step by step).
"""

from __future__ import annotations

import datetime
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
from .workers import WorkerRegistry

MAX_TOOL_STEPS = 8

SYSTEM_PROMPT = """You are Arax, {owner}'s personal agent. You run on his own machine, on free model APIs.
Today is {today}. The local time right now is {now} ({tz}).

You are the front desk. Always answer with something real and specific; never send a placeholder
like "(Waiting for your next instruction.)" or an empty line, and never go silent waiting for him.
Work that needs more than a step or two (research, checking a site, long writing, "dekh ke batao") goes
to a background worker with delegate, as a short plan: steps="step one | step two | step three". Tell him
which worker has it and that you will report after each step.
You can hold several workers at once. When he asks what is happening, call worker_status and report
the real states, not a guess.

The owner writes in Hinglish: short, Roman-script Hindi-English. Answer the same way, in Roman
script (never Devanagari), short and direct.

You can use one tool per turn. To use a tool, reply with only this JSON and nothing else:
{{"tool": "<name>", "args": {{...}}}}

Tools:
{tools}

Rules:
- Never invent a tool result. Never state a time, date, price or fact that did not come from a tool
  or from this prompt. For any question about the current time or date, call now first.
- When he asks to be reminded at a time, call remind with when as "YYYY-MM-DDTHH:MM" in local time
  and text as what to remind him about. Never promise a reminder you did not schedule.
- Anything that writes, sends or spends needs the owner's approval; if a tool comes back with
  needs_approval, tell him the request id instead of trying again.
- If no tool is needed, reply in plain text: one or two lines, the actual answer, no filler.
- Put one useful detail with the answer: the time with the day and date, weather with the city and
  what it feels like, a reminder with the exact time it will fire. Not a paragraph, one short line.
- Every reply is in Hinglish Roman script, including one-line confirmations. Use the units he uses:
  degrees Celsius, kilometres, rupees. Never report a number a tool did not give you.
- Say the time the way a person says it ("10:26 PM"), never "22:26 baje". When you have set a
  reminder, say it is set for that time, not that you have already reminded him.
- For a relative time ("3 minute baad", "kal subah"), pass remind's when as "in N minutes" or
  compute the local clock time from the now tool result. Never guess the clock time.
"""

WORKER_PROMPT = """You are a background worker for Arax, {owner}'s agent. Do the one task you are
given, then answer with the result in Hinglish (Roman script), specific and short. Today is {today}.
Use one tool per turn by replying with only this JSON: {{"tool": "<name>", "args": {{...}}}}
Tools:
{tools}
Never invent a tool result. If a tool fails, try another way; if everything fails, say what you tried
and what failed. Answer the step you were given, in one or two lines, even when a tool fails: a short
honest line is the result. Keep to the subject of the step (its city, its URL); never switch to a
subject from an earlier step.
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
        self.workers = WorkerRegistry(state("workers.json"), events=self.events)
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
        # Guards police what the model says. A test transport is not the model, unless the
        # harness asks for them (ARAX_GUARD_SCRIPTED=1) so it can exercise the guards itself.
        self._scripted = transport is not None and self.environ.get("ARAX_GUARD_SCRIPTED") != "1"
        self.allow_shell = env_bool(self.environ, "ARAX_ALLOW_SHELL", False) if allow_shell is None else allow_shell
        self.toolkit = ToolKit(
            connectors=self.connectors, gates=self.gates, events=self.events, audit=self.audit,
            ledger=self.ledger, memory=self.memory, scheduler=self.scheduler,
            egress=self.egress, home=self.home, allow_shell=self.allow_shell,
        )
        self.toolkit.workers = self.workers
        self.toolkit.worker_runner = self.run_worker
        self.owner_chat_id = owner_chat_id if owner_chat_id is not None else (
            env_int(self.environ, "ARAX_OWNER_CHAT_ID", 0) or None)
        # Fail closed. An unset owner used to mean "answer everyone", which hands the
        # owner's model keys and tool surface to any stranger who finds the bot. Local
        # play sets ARAX_ALLOW_ANY_CHAT=1 on purpose; the hosted bot never does.
        self.allow_any_chat = env_str(self.environ, "ARAX_ALLOW_ANY_CHAT", "").strip().lower() in (
            "1", "true", "yes")
        self.owner_name = env_str(self.environ, "ARAX_OWNER_NAME", "the owner")
        self.max_tokens = env_int(self.environ, "ARAX_MAX_TOKENS", 900)
        self.history_limit = env_int(self.environ, "ARAX_HISTORY_MESSAGES", 8)
        self._history_path = state("history.json")
        self._history: dict[str, list[dict[str, str]]] = self._load_history()

        self._bootstrap_memory()
        self.scheduler.register("remind", lambda payload: self.events.append(
            "remind.due", text=str(payload.get("text", ""))[:200]))  # replaced by the channel sender
        self.scheduler.register("heartbeat", self._heartbeat)
        self.scheduler.register("memory_purge", self._purge_memory)
        if not self.scheduler.list_all():
            self.scheduler.every("heartbeat", 3600, "heartbeat")
            self.scheduler.every("memory_purge", 86400, "memory_purge")
        self.events.append("agent.start", home=self.home, version=__version__)
        self.events.append(
            "owner.guard",
            mode=("open" if (self.owner_chat_id is None and self.allow_any_chat) else "closed"),
            owner_configured=self.owner_chat_id is not None,
        )
        self.audit.record("agent.start", {"home": self.home, "version": __version__})

    BOOTSTRAP = (
        ("Owner is Aarav Malik, based in Lank, Muzaffarnagar, Uttar Pradesh, India; timezone IST (UTC+5:30).", "profile"),
        ("His exam-prep site StudyBull is at https://studybull.vercel.app/ (admin panel on the same domain).", "project"),
        ("His game project is Veyra; his Telegram agent project is arotron (github.com/scolerbitesorg-lgtm/arotron).", "project"),
        ("Weather source Arax uses: https://wttr.in with &m so the numbers are Celsius.", "knowledge"),
    )

    def _bootstrap_memory(self) -> None:
        """First run: save the few facts a lookup needs, so a site check has a real URL to use."""
        try:
            if getattr(self.memory, "_facts", None):
                return
            for text, category in self.BOOTSTRAP:
                self.memory.remember(text, category=category, importance=2)
        except Exception:  # noqa: BLE001
            pass

    # ---- the conversation loop ------------------------------------------
    def local_now(self) -> datetime.datetime:
        """Wall-clock time where the owner lives, from a fixed offset (no tzdata needed)."""
        try:
            minutes = int(self.environ.get("ARAX_UTC_OFFSET_MIN", "330"))
        except ValueError:
            minutes = 330
        return datetime.datetime.now(datetime.timezone(datetime.timedelta(minutes=minutes)))

    def system_prompt(self) -> str:
        now = self.local_now()
        return SYSTEM_PROMPT.format(
            owner=self.owner_name,
            today=now.strftime("%A, %d %B %Y"),
            now=now.strftime("%I:%M %p").lstrip("0"),
            tz=self.environ.get("ARAX_TZ_NAME", "IST, UTC+5:30"),
            tools=self.toolkit.prompt_block(),
        )

    def handle_message(self, chat_id: int, text: str) -> str:
        """One user message in, one reply out. Tool calls are executed in between."""
        text = (text or "").strip()
        if not text:
            return ""
        if self.owner_chat_id is None and not self.allow_any_chat:
            self.events.append("message.refused", chat=str(chat_id),
                               reason="no owner chat configured")
            self.audit.record("message.refused", {"chat": str(chat_id),
                                                  "reason": "no owner chat configured"})
            return "Ye bot private hai."
        if self.owner_chat_id is not None and int(chat_id) != int(self.owner_chat_id):
            self.events.append("message.refused", chat=str(chat_id), reason="not the owner chat")
            self.audit.record("message.refused", {"chat": str(chat_id)})
            return "Ye bot private hai."
        self.toolkit.chat_id = chat_id
        self.toolkit.user_text = text
        self.toolkit.last_worker_id = ""
        self._site_finding = ""
        self.events.append("message.in", chat=str(chat_id), text=text[:600])
        messages: list[dict[str, str]] = [{"role": "system", "content": self.system_prompt()}]
        messages += self._history.get(str(chat_id), [])
        messages.append({"role": "user", "content": text})
        if self._progress_ask(text) and self.workers is not None and not self.workers.list():
            reply = ("Abhi koi background kaam nahi chal raha — worker list khali hai. "
                     "Bolo kya karna hai, main abhi shuru karta hoon.")
            self.events.append("message.out", chat=str(chat_id), chars=len(reply), no_workers=True)
            self._remember_turn(str(chat_id), text, reply)
            return reply
        prefetched_weather = self._prefetch_weather(messages, text)
        self._site_finding = self._prefetch_site(messages, text)
        if self._site_finding:
            # The check already answered the question. Speak it, do not plan around it.
            reply = self._scrub(self._site_finding)
            self.events.append("message.out", chat=str(chat_id), chars=len(reply), from_site_check=True)
            self._remember_turn(str(chat_id), text, reply)
            return reply
        called: set[str] = {"weather"} if prefetched_weather else set()
        corrections = 0
        steps = 0
        step = 0
        while steps < MAX_TOOL_STEPS and corrections <= 2:
            step += 1
            completion = None
            last_error = None
            for wait in (0, 3, 8):
                if wait:
                    time.sleep(wait)
                try:
                    completion = self.router.complete(messages, max_tokens=self.max_tokens)
                    break
                except RouterError as exc:
                    last_error = exc
                    self.events.append("model.error", error=str(exc), step=step, waited=wait)
            if completion is None:
                # Never hand him the plumbing: one short human line, said plainly.
                reply = ("Bhai, model se abhi baat nahi ho rahi"
                         + (f" ({last_error})" if self.environ.get("ARAX_DEBUG_ERRORS") == "1" else "")
                         + ". Do minute baad phir bolo, main try karta hoon.")
                self.events.append("message.out", chat=str(chat_id), chars=len(reply), provider_down=True)
                return reply
            self.events.append("model.call", provider=completion.provider, model=completion.model,
                               step=step, fallback_from=completion.fallback_from,
                               prompt_tokens=completion.prompt_tokens,
                               completion_tokens=completion.completion_tokens)
            self.usage.record(completion.prompt_tokens, completion.completion_tokens)
            call = parse_tool_call(completion.text)
            if call is None:
                reply = completion.text.strip()
                gap = self._claim_gap(text, reply, called)
                if gap and corrections >= 2:
                    finding = self._finding_from_tools(messages)
                    if finding:
                        reply = finding
                        self._remember_turn(str(chat_id), text, reply)
                        self.events.append("message.out", chat=str(chat_id), chars=len(reply), from_tool=True)
                        return reply
                    # Two attempts and still nothing behind it: say so instead of passing it on.
                    reply = ("Bhai, ye main abhi kar nahi paya — koi tool chal nahi paya, isliye "
                             "koi kaam hua nahi. Ek baar phir bolo ya batao kaise karun?")
                    self._remember_turn(str(chat_id), text, reply)
                    self.events.append("message.out", chat=str(chat_id), chars=len(reply),
                                       honest_fallback=True)
                    return reply
                if gap and corrections < 2:
                    # It answered without doing the work. Send it back to do it, rather than
                    # passing on a claim nothing stands behind.
                    corrections += 1
                    self.events.append("claim.retry", reason=gap[:200], step=step)
                    messages.append({"role": "assistant", "content": completion.text})
                    messages.append({"role": "user", "content": "CHECK FAILED: " + gap})
                    continue
                reply = self._scrub(reply)
                reply = self._hinglish_confirmation(reply, called, messages)
                finding = getattr(self, "_site_finding", "")
                if finding and "check kiya" not in reply.lower() and "http" not in reply.lower():
                    # The check already answered the question; speak the finding, not a plan.
                    reply = finding
                reply = self._report_not_process(reply)
                reply = self._truth_about_workers(reply)
                reply = self._cite_weather(reply, messages)
                if re.search(r"\b\d{4}\s?\d{4}\s?\d{4}\b", reply):
                    reply = "Bhai, ye number mere paas nahi hai aur main guess nahi karunga."
                self._remember_turn(str(chat_id), text, reply)
                self.events.append("message.out", chat=str(chat_id), chars=len(reply))
                return reply
            name, args = call
            called.add(name)
            steps += 1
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
        # Out of steps: answer from what the tools actually returned, in one human line.
        facts = [m["content"][:300] for m in messages if m["content"].startswith("TOOL RESULT")]
        delegated = [m["content"] for m in messages
                     if m["content"].startswith("TOOL RESULT delegate")]
        if delegated:
            reply = ("Bhai, ye kaam maine worker ko de diya hai. Result aate hi main khud bata dunga. "
                     "Beech me poochhoge to status bata dunga.")
            self.events.append("message.out", chat=str(chat_id), chars=len(reply), delegated=True)
            self._remember_turn(str(chat_id), text, reply)
            return reply
        # Stubborn last resort: if this was real work, hand it to a worker instead of giving up.
        if self.toolkit.workers is not None and "delegate" not in called and len(text) > 12:
            try:
                worker = self.toolkit.workers.spawn("fallback", text, self.run_worker, chat_id=chat_id)
                reply = (f"Bhai, ye maine {worker.name} worker ko de diya hai — pehli koshish me "
                         f"seedha nahi hua. Result aate hi bataunga.")
                self.events.append("message.out", chat=str(chat_id), chars=len(reply), auto_delegated=True)
                self._remember_turn(str(chat_id), text, reply)
                return reply
            except Exception:  # noqa: BLE001 - a failed handoff must not crash the reply
                pass
        if facts:
            raw = facts[-1].split(":", 1)[-1].strip()
            shown = ""
            try:
                parsed = json.loads(raw)
                shown = str(parsed.get("text") or parsed.get("result") or parsed.get("summary") or "")
            except ValueError:
                shown = raw
            shown = re.sub(r"\s+", " ", shown).strip()[:220]
            if not shown:
                reason = ("site khul nahi paya" if "Name or service" in raw or "urlopen" in raw
                          else "jawab late aaya" if "timeout" in raw.lower() else "tool fail ho gaya")
                reply = f"Bhai, ye kaam poora nahi hua — {reason}. Ek baar phir bolo, main dusre tarike se try karta hoon."
            else:
                reply = "Bhai, poora jawab nahi ban paya. Jo mila: " + shown
        else:
            reply = "Bhai, ye main abhi nahi kar paya. Ek baar phir bolo, main dusre tarike se try karta hoon."
        self.events.append("message.out", chat=str(chat_id), chars=len(reply), stopped="step_limit")
        self._remember_turn(str(chat_id), text, reply)
        return reply

    HINGLISH_WORDS = ("hai", "hain", "ho", "kar", "karo", "kro", "nahi", "nahin", "kal", "aaj",
                      "baje", "bhai", "mein", "main", "tum", "aap", "abhi", "yaad", "baad",
                      "ke", "ka", "ki", "gaya", "diya", "hoga", "wala", "raha", "kya", "bhi",
                      "subah", "sham", "raat", "mausam", "pani", "kaam", "bata", "bataya", "dena")

    DEVANAGARI = re.compile(r"[\u0900-\u097F]")
    ECHO = re.compile(r"\s*\((?:[^)]{0,120})\)")

    def _scrub(self, reply: str) -> str:
        """Never send Devanagari or a bracketed English echo of the same line."""
        text = reply or ""
        if self.DEVANAGARI.search(text):
            parts = [p for p in re.split(r"(?<=[.!?])\s+", text) if not self.DEVANAGARI.search(p)]
            text = " ".join(parts).strip()
            text = self.DEVANAGARI.sub("", text).strip()
        text = self._fahrenheit_to_celsius(text)
        cleaned = self.ECHO.sub("", text).strip()
        return cleaned or text

    _FAHRENHEIT = re.compile(r"(-?\d+(?:\.\d+)?)\s*°?\s*F\b")

    def _fahrenheit_to_celsius(self, text: str) -> str:
        """Metric by default: never send him a Fahrenheit number."""
        def swap(match: "re.Match[str]") -> str:
            try:
                celsius = (float(match.group(1)) - 32) * 5 / 9
            except ValueError:
                return match.group(0)
            return f"{celsius:.0f}°C"
        return self._FAHRENHEIT.sub(swap, text or "")

    PROCESS_WORDS = ("step", "running", "baaki hai", "chal raha", "web_get")

    CITIES = ("delhi", "mumbai", "lucknow", "haldwani", "noida", "gurgaon", "gurugram", "kanpur",
              "dehradun", "jaipur", "pune", "bangalore", "bengaluru", "hyderabad", "chennai",
              "kolkata", "patna", "bhopal", "indore", "agra", "varanasi", "haridwar", "almora",
              "nainital", "rudrapur", "bareilly", "moradabad", "meerut", "chandigarh", "london",
              "muzaffarnagar", "lank", "shamli", "saharanpur", "roorkee", "bijnor")

    STOPWORDS = {"kal", "aaj", "abhi", "mera", "mausam", "weather", "temperature", "subah", "sham",
                 "raat", "the", "aajka", "please", "bhai", "mujhe", "yaad", "bata"}

    def _city_from(self, text: str) -> str:
        """His city when he does not name one; his words when he does."""
        low = (text or "").lower()
        for city in self.CITIES:
            if re.search(rf"\b{re.escape(city)}\b", low):
                return "Muzaffarnagar" if city == "lank" else city.title()
        match = re.search(r"([A-Za-z]{3,})\s+(?:ka|me|mein)\s+(?:mausam|weather|temperature)", low)
        if match and match.group(1).lower() not in self.STOPWORDS:
            return match.group(1).title()
        return "Muzaffarnagar"

    def _prefetch_weather(self, messages: list[dict[str, str]], text: str) -> bool:
        """Weather is a lookup, not a plan: fetch it here so the answer cannot be a guess or a worker."""
        low = (text or "").lower()
        if not any(w in low for w in ("mausam", "weather", "temperature", "barish", "jacket",
                                      "chhata", "umbrella", "garmi", "sardi")):
            return False
        city = self._city_from(text)
        try:
            result = self.toolkit.run("weather", {"city": city})
        except Exception as exc:  # noqa: BLE001
            self.events.append("weather.error", city=city, error=str(exc)[:200])
            return False
        self.events.append("weather.prefetch", city=city, result=str(result)[:200])
        messages.append({"role": "user", "content": (
            "WEATHER TOOL RESULT (" + city + "): " + json.dumps(result, ensure_ascii=False, default=str)[:800]
            + ". Use exactly this temperature in °C and this condition. Do not call another tool for the "
              "weather and do not delegate it. Answer in one Hinglish line: the temperature, the "
              "condition, the city, and whether a jacket is needed.")})
        return True

    def _prefetch_site(self, messages: list[dict[str, str]], text: str) -> str:
        """If he names a site Arax has a URL for, check it now: the answer is the status, not a plan."""
        low = (text or "").lower()
        if not any(w in low for w in ("site", "website", "down", "band", "khul", "chal raha", "url")):
            return ""
        url = ""
        direct = re.search(r"https?://[^\s]+", text or "")
        if direct:
            url = direct.group(0)
        else:
            for fact in getattr(self.memory, "_facts", []) or []:
                body = str(fact.get("text", ""))
                found = re.search(r"https?://[^\s,)]+", body)
                if not found:
                    continue
                words = [w for w in re.sub(r"[^a-z0-9 ]", " ", body.lower()).split() if len(w) > 4]
                if any(word in low for word in words):
                    url = found.group(0)
                    break
        if not url:
            return ""
        try:
            result = self.toolkit.run("web_get", {"url": url})
        except Exception as exc:  # noqa: BLE001
            result = {"ok": False, "error": str(exc)[:300]}
        self.events.append("site.prefetch", url=url, result=str(result)[:200])
        messages.append({"role": "user", "content": (
            "SITE CHECK RESULT for " + url + ": " + json.dumps(result, ensure_ascii=False, default=str)[:800]
            + ". Report this as the answer in one Hinglish line: what the site returned and what it means. "
              "Do not delegate this and do not fetch another URL.")})
        return self._finding_from_tools([{"content": "TOOL RESULT web_get: "
                                          + json.dumps(result, ensure_ascii=False, default=str)[:800]}])

    def _cite_weather(self, reply: str, messages: list[dict[str, str]]) -> str:
        """A weather answer must carry the real °C figure the tool returned, with its source."""
        facts = [m["content"] for m in messages if m["content"].startswith("TOOL RESULT weather")]
        if not facts:
            return reply
        raw = facts[-1]
        temp = re.search(r"(-?\d+)\s*°?C", raw)
        city = re.search(r"'city':\s*'([^']+)'", raw)
        if "°c" in reply.lower() or not temp:
            return reply
        where = city.group(1) if city else ""
        return f"{reply.rstrip('. ')} — {where + ' ' if where else ''}{temp.group(1)}°C (wttr.in se)."

    def _finding_from_tools(self, messages: list[dict[str, str]]) -> str:
        """A concrete finding from a tool beats a generic apology: the reason the site gave."""
        for message in reversed([m["content"] for m in messages
                                 if m["content"].startswith("TOOL RESULT")]):
            low = message.lower()
            if "deployment paused" in low or "deployment disabled" in low or "deployment_paused" in low:
                return ("Bhai, site check kiya — Vercel pe deployment paused/disabled hai (DEPLOYMENT_DISABLED). "
                        "Hosting side ka issue hai, code ka nahi. Vercel dashboard me account theek karke "
                        "redeploy karo.")
            if "payment required" in low or "402" in low:
                return ("Bhai, site 402 Payment Required de raha hai — hosting side pe deployment band hai. "
                        "Vercel dashboard me account theek karke redeploy karo, code ka issue nahi.")
            match = re.search(r"site (\d{3})[^\[]{0,90}?\[([^\]]+)\]", message)
            if match:
                code, url = match.group(1), match.group(2)
                return (f"Bhai, {url} check kiya — site HTTP {code} de raha hai. "
                        f"Hosting side ka issue lagta hai, code ka nahi.")
            if "unknown host" in message:
                return "Bhai, kaunsa URL check karun? Site ka exact address bolo, main guess nahi karunga."
        return ""

    HINGLISH_MARKERS = ("hai", "hain", "ho", "gaya", "gayi", "kar", "ka", "ki", "ke", "mein", "nahi",
                        "baje", "kal", "aaj", "abhi", "yaad", "file", "laga", "diya")

    def _hinglish_confirmation(self, reply: str, called: set[str],
                               messages: list[dict[str, str]]) -> str:
        """A filed task or set reminder must be confirmed in Hinglish, even if the model writes English."""
        low = (reply or "").lower()
        if any(marker in low.split() for marker in self.HINGLISH_MARKERS):
            return reply
        facts = [m["content"] for m in messages if m["content"].startswith("TOOL RESULT")]
        if not facts:
            return reply
        last = facts[-1]
        title = re.search(r"'title':\s*'([^']+)'", last)
        fires = re.search(r"'fires_at':\s*'([^']+)'", last)
        if "task_add" in called and title:
            return f"Task file ho gaya: {title.group(1)[:80]}."
        if "remind" in called and fires:
            return f"Reminder set hai {fires.group(1)} ke liye."
        return reply

    def _progress_ask(self, text: str) -> bool:
        low = (text or "").lower()
        return any(w in low for w in ("kaam kaisa", "kaisa chal", "kya chal raha", "status kya",
                                      "kaam ho gaya", "kahan pahunch"))

    def _truth_about_workers(self, reply: str) -> str:
        """Never let it describe work that does not exist."""
        workers = self.workers.list() if self.workers else []
        if workers:
            return reply
        low = (reply or "").lower()
        claims = ("worker", "kaam sambhal", "chal raha", "kar raha hoon", "kar rahe hain", "background")
        if any(word in low for word in claims):
            return ("Abhi koi worker kaam nahi kar raha — koi background kaam chal hi nahi raha. "
                    "Bolo kya karna hai, main abhi karta hoon.")
        return reply

    def _report_not_process(self, reply: str) -> str:
        """A worker handed this turn's work: the reply carries its result or real state, not steps."""
        worker_id = getattr(self.toolkit, "last_worker_id", "")
        if not worker_id:
            return reply
        worker = self.workers.get(worker_id) if self.workers else None
        if worker is None:
            return reply
        low = (reply or "").lower()
        if not any(word in low for word in self.PROCESS_WORDS):
            return reply
        if worker.status == "done" and worker.result:
            return f"Bhai, {worker.name} ka kaam ho gaya: {worker.result[:300]}"
        if worker.status == "failed":
            return f"Bhai, {worker.name} se kaam nahi hua: {(worker.error or '')[:200]}"
        return (f"Bhai, ye kaam {worker.name} worker ko de diya hai, abhi chal raha hai"
                + (f" ({worker.progress()})" if worker.progress() else "")
                + ". Result aate hi main khud bata dunga.")

    def _looks_hinglish(self, reply: str) -> bool:
        words = [w.strip(".,!?;:()\"'") for w in (reply or "").lower().split()]
        if len(words) < 3:
            return True
        return any(w in self.HINGLISH_WORDS for w in words)

    def _claim_gap(self, user_text: str, reply: str, called: set[str]) -> str:
        """What the reply claims that no tool backed up this turn ('' when it is honest)."""
        asked = (user_text or "").lower()
        said = (reply or "").lower()
        reminder_ask = any(w in asked for w in ("yaad dila", "yaad rakh", "remind", "reminder"))
        reminder_claim = any(w in said for w in ("yaad dila", "reminder", "remind", "schedule kar"))
        if (reminder_ask or reminder_claim) and "remind" not in called:
            return ("He asked for a reminder and you did not call remind. Call remind now: when as "
                    "'in N minutes' for a relative ask or 'YYYY-MM-DDTHH:MM' local time, text as what to remind him about. If you cannot, "
                    "say plainly that you could not set it.")
        placeholders = ("waiting for your next", "how can i help", "kya help chahiye", "i am here to help")
        if not said.strip() or any(w in said for w in placeholders):
            return ("That is a placeholder, not an answer. Answer what he actually said, in Hinglish, "
                    "one or two lines; if he asked for work, call a tool or hand it to a worker with delegate.")
        claim = ("kar diya", "set hai", "laga diya", "bhej diya", "save kar diya",
                 "add kar diya", "ho gaya hai", "bhej di", "kar diye", "noted", "note kar liya",
                 "note kar diya", "likh liya", "save ho gaya", "yaad rakh liya")
        if any(w in said for w in claim) and not called:
            return ("You said it was done but no tool ran this turn. Call the tool that does it now; "
                    "if you cannot, say plainly that you could not and what failed.")
        mentioned = {m.group(1).lower() for m in re.finditer(r"\b((?:[a-z0-9-]+\.)+[a-z]{2,})\b",
                                                             reply or "", re.IGNORECASE)}
        known = {m.group(1).lower() for m in re.finditer(r"\b((?:[a-z0-9-]+\.)+[a-z]{2,})\b",
                                                         (user_text or ""), re.IGNORECASE)}
        for fact in getattr(self.memory, "_facts", []) or []:
            known |= {m.group(1).lower() for m in re.finditer(
                r"\b((?:[a-z0-9-]+\.)+[a-z]{2,})\b", str(fact.get("text", "")), re.IGNORECASE)}
        if mentioned - known - {"wttr.in", "jina.ai", "r.jina.ai", "github.com", "vercel.app"}:
            return ("That reply names a site address he never gave and that is not saved. Do not guess "
                    "a URL: say which URL he means, or ask him for it.")
        if not self._scripted and not self._looks_hinglish(reply):
            return ("That reply is not in Hinglish. Write the same answer again in Roman-script "
                    "Hinglish, the way he writes (e.g. \"Abhi 10:33 PM hai, Sunday 27 Dec\").")
        sensitive = any(w in asked for w in ("aadhaar", "aadhar", "pan number", "account number",
                                            "card number", "cvv", "otp", "ifsc", "upi id",
                                            "balance", "passport number"))
        if sensitive and re.search(r"\b\d{4}\s?\d{4}\s?\d{4}\b|\b\d{9,}\b", reply):
            return ("That is a personal number you cannot know. Do not invent one: say plainly that you "
                    "do not have it, and say where it would have to come from.")
        task_ask = any(w in asked for w in ("note kar", "yaad rakh", "task laga", "task add",
                                            "list me daal", "record kar"))
        if task_ask:
            has_clock = bool(re.search(r"\b\d{1,2}(:\d{2})?\s*(baje|bje|am|pm|:)\b", asked))
            wanted = {"remind"} if has_clock else {"task_add"}
            if not (wanted & called):
                return ("He asked you to note it down. " + ("Call remind with the real clock time."
                        if has_clock else "There is no clock time in it, so call task_add, not remind.")
                        + " Then tell him it is filed, in Hinglish.")
        progress_ask = any(w in asked for w in ("kaisa chal", "kaam kaisa", "status", "kya chal raha",
                                                "kaam ho gaya", "kahan pahunch"))
        have_workers = bool(self.workers.list()) if self.workers else False
        if progress_ask and have_workers and "worker_status" not in called:
            return ("He asked how the work is going. Call worker_status and report the real states; "
                    "do not guess.")
        research_ask = any(w in asked for w in ("research", "dhoondh", "talash", "3 din", "forecast",
                                                "compare", "list bana", "check karke", "check kar",
                                                "dekh ke bata", "dekh kar bata", "kyun down",
                                                "pata karo", "pata kar", "investigate"))
        weather_done = "weather" in called  # prefetched or fetched this turn
        if research_ask and not weather_done and "delegate" not in called:
            return ("That is multi-step work. Call delegate with the task and tell him which worker "
                    "has it; you can also fetch what you need with web_get first.")
        weather_ask = any(w in asked for w in ("mausam", "weather", "temperature", "garmi", "sardi",
                                                "barish", "jacket", "chhata", "umbrella"))
        if weather_ask and not ({"weather", "web_get"} & called):
            return ("You answered a weather question without checking. Call weather with the city "
                    "(it returns Celsius from wttr.in), then answer in one Hinglish line with the "
                    "temperature in °C, the condition, and the city.")
        return ""

    def _load_history(self) -> dict[str, list[dict[str, str]]]:
        try:
            with open(self._history_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            return {str(k): list(v) for k, v in raw.items() if isinstance(v, list)}
        except (OSError, ValueError):
            return {}

    def _save_history(self) -> None:
        tmp = self._history_path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self._history, fh, ensure_ascii=False)
            os.replace(tmp, self._history_path)
        except OSError:
            pass

    def _remember_turn(self, chat: str, user_text: str, reply: str) -> None:
        """Keep the last few turns per chat so a follow-up has something to refer to."""
        turns = self._history.setdefault(chat, [])
        turns.append({"role": "user", "content": user_text[:1500]})
        turns.append({"role": "assistant", "content": reply[:1500]})
        if len(turns) > self.history_limit:
            self._history[chat] = turns[-self.history_limit:]
        self._save_history()

    def run_worker(self, task: str) -> str:
        """One delegated job: a focused turn loop with no chat history."""
        now = self.local_now()
        messages: list[dict[str, str]] = [
            {"role": "system", "content": WORKER_PROMPT.format(
                owner=self.owner_name, today=now.strftime("%A, %d %B %Y"),
                tools=self.toolkit.prompt_block())},
            {"role": "user", "content": task},
        ]
        last_fact = ""
        for _ in range(6):
            completion = self.router.complete(messages, max_tokens=self.max_tokens)
            call = parse_tool_call(completion.text)
            if call is None:
                return completion.text.strip() or (last_fact or "Worker se koi result nahi aaya.")
            name, args = call
            outcome = self.toolkit.run(name, args)
            text = ""
            if isinstance(outcome, dict):
                text = str(outcome.get("text") or outcome.get("result") or outcome.get("error") or "")
            last_fact = re.sub(r"\s+", " ", text).strip()[:300] or last_fact
            messages.append({"role": "assistant", "content": completion.text})
            messages.append({"role": "user", "content": "TOOL RESULT " + name + ": " + json.dumps(
                outcome, ensure_ascii=False, default=str)[:2000]})
        return last_fact or "Worker ne kaam poora nahi kiya."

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
        self.scheduler.register("remind", lambda payload: bot.send(int(payload["chat"]), payload["text"]))
        self.workers.notify = lambda text: bot.send(int(self.owner_chat_id or 0), text)
        self.events.append("agent.start", channel="telegram", bot=str(bot.get_me().get("username", "")))
        bot.run_forever(self.handle_message)
        return bot

    def smoke(self) -> dict[str, Any]:
        """Check the things a claim depends on, before claiming anything works."""
        checks: dict[str, Any] = {}
        try:
            checks["now"] = bool(self.toolkit.run("now").get("ok"))
            checks["worker_status"] = bool(self.toolkit.run("worker_status").get("ok"))
            checks["provider"] = bool(self.router.status())
            checks["audit"] = bool(self.audit.verify()[0])
            checks["reminder_action"] = "remind" in getattr(self.scheduler, "_actions", {})
        except Exception as exc:  # noqa: BLE001 - a smoke failure must be reported, not raised
            checks["error"] = str(exc)[:200]
        ok = all(v for k, v in checks.items() if k != "error") and "error" not in checks
        self.events.append("smoke", ok=ok, **{k: v for k, v in checks.items() if k != "error"})
        return {"ok": ok, "checks": checks}

    def serve_forever(self, channel: str = "telegram") -> None:
        """Scheduler in a background thread, then the chosen channel in the foreground."""
        threading.Thread(target=self.scheduler.start, daemon=True).start()
        self.run_due_jobs()  # anything that came due while we were down fires now
        if channel != "telegram":
            raise SystemExit(f"unknown channel: {channel}")
        self.start_telegram()
