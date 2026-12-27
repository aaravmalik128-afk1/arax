"""Tool registry: every capability the model can use, declared once with a schema.

Each tool is registered on the connector registry (schema validation plus
bounded retries) and routed through the approval gate before it runs. Reads
run straight away; anything that writes, sends, or spends waits for a yes.

Adding a tool means one register() call: the prompt, the gate, the audit log
and the observation stream all pick it up from there.
"""

from __future__ import annotations


import datetime
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse
from dataclasses import dataclass
from typing import Any, Callable

# Tools whose worst case is reading Arax's own state or a public page, plus the
# three that only write to Arax's own ledger and memory. Anything that touches
# the file system, a shell or money needs an approval.
LOW_RISK_DEFAULT = ("now", "recall", "remember", "task_add", "task_done", "task_list",
                    "schedule_list", "memory_stats", "audit_verify", "web_get", "remind",
                    "delegate", "worker_status", "weather")

MAX_FILE_BYTES = 200_000

HOST = re.compile(r"\b((?:[a-z0-9-]+\.)+[a-z]{2,})\b", re.IGNORECASE)
BASE_HOSTS = {"wttr.in", "r.jina.ai", "api.github.com", "github.com", "example.com"}


def hosts_in(text: str) -> set[str]:
    return {m.group(1).lower() for m in HOST.finditer(text or "")}

_FAHRENHEIT = re.compile(r"(-?\d+(?:\.\d+)?)\s*°?\s*F\b")


def _to_metric(text: str) -> str:
    """He is in India: anything a source gives in Fahrenheit is converted to Celsius."""
    def swap(match: "re.Match[str]") -> str:
        try:
            celsius = (float(match.group(1)) - 32) * 5 / 9
        except ValueError:
            return match.group(0)
        return f"{celsius:.0f}°C"
    return _FAHRENHEIT.sub(swap, text or "")
MAX_SHELL_SECONDS = 30
MAX_WEB_BYTES = 200_000


@dataclass
class ToolSpec:
    name: str
    description: str
    handler: Callable[..., Any]
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    low_risk: bool = False


class ToolKit:
    """Registers Arax's tools and runs them under the gate."""

    def __init__(self, connectors: Any, gates: Any, events: Any, audit: Any,
                 ledger: Any = None, memory: Any = None, scheduler: Any = None,
                 egress: Any = None, home: str = ".", allow_shell: bool = False):
        self.connectors = connectors
        self.gates = gates
        self.events = events
        self.audit = audit
        self.ledger = ledger
        self.memory = memory
        self.scheduler = scheduler
        self.egress = egress
        self.home = home
        self.allow_shell = allow_shell
        self.workers: Any = None
        self.last_worker_id: str = ""
        self.worker_runner: Any = None
        self.chat_id: int | None = None  # set per turn: who to answer, and where a reminder goes
        self.user_text: str = ""  # the message being answered, for relative-time reminders
        self._specs: dict[str, ToolSpec] = {}
        self.register_builtins()

    # ---- registration ----------------------------------------------------
    def register(self, spec: ToolSpec) -> None:
        self._specs[spec.name] = spec
        self.connectors.register(
            spec.name, spec.handler,
            schema={"required": list(spec.required), "optional": list(spec.optional)},
            description=spec.description,
        )

    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def prompt_block(self) -> str:
        lines = []
        for spec in self._specs.values():
            args = ", ".join(list(spec.required) + [f"{o}?" for o in spec.optional]) or "no arguments"
            gate = "" if spec.low_risk else " [needs owner approval]"
            lines.append(f"- {spec.name}({args}): {spec.description}{gate}")
        return "\n".join(lines)

    def register_builtins(self) -> None:
        self.register(ToolSpec(
            "now", "Current date and time on this machine.", self._now, low_risk=True))
        self.register(ToolSpec(
            "recall", "Search Arax's saved facts about the owner.", self._recall,
            required=("query",), optional=("limit",), low_risk=True))
        self.register(ToolSpec(
            "remember", "Save a durable fact about the owner or the work.", self._remember,
            required=("text",), optional=("category",), low_risk=True))
        self.register(ToolSpec(
            "task_add", "File a task in the durable ledger.", self._task_add,
            required=("title",), optional=("due_in_hours",), low_risk=True))
        self.register(ToolSpec(
            "task_list", "List open tasks.", self._task_list, low_risk=True))
        self.register(ToolSpec(
            "task_done", "Close a task with the evidence that it finished.", self._task_done,
            required=("task_id", "evidence"), low_risk=True))
        self.register(ToolSpec(
            "schedule_list", "List background schedules and their status.", self._schedule_list, low_risk=True))
        self.register(ToolSpec(
            "remind", "Schedule a one-shot reminder message to the owner. For a relative time "
            "('3 minute baad') pass when as 'in 3 minutes'; otherwise a local 'YYYY-MM-DDTHH:MM'.",
            self._remind, required=("text", "when"), low_risk=True))
        self.register(ToolSpec(
            "memory_stats", "How many facts are saved, alive and expired.", self._memory_stats, low_risk=True))
        self.register(ToolSpec(
            "audit_verify", "Re-verify the audit hash chain.", self._audit_verify, low_risk=True))
        self.register(ToolSpec(
            "web_get", "Fetch a public web page as text.", self._web_get,
            required=("url",), low_risk=True))
        self.register(ToolSpec(
            "weather", "Current weather for a city, in Celsius, from wttr.in.", self._weather,
            required=("city",), low_risk=True))
        self.register(ToolSpec(
            "write_file", "Write a text file inside the Arax workspace.", self._write_file,
            required=("path", "content")))
        self.register(ToolSpec(
            "delegate", "Hand real work to a background worker, optionally as a list of steps "
            "(steps: 'a | b | c'). Returns the worker's name and id; tell the owner which worker got it.",
            self._delegate, required=("task",), optional=("worker_name", "steps"), low_risk=True))
        self.register(ToolSpec(
            "worker_status", "What each background worker is doing, with its result or error.",
            self._worker_status, optional=("worker_id",), low_risk=True))
        self.register(ToolSpec(
            "self_test", "Run Arax's own test suite and report pass/fail.", self._self_test))
        self.register(ToolSpec(
            "self_patch", "Change one of Arax's own files on a git branch, run the suite, keep the "
            "change only if the suite is green, otherwise roll it back.",
            self._self_patch, required=("path", "content")))

        self.register(ToolSpec(
            "run_shell", "Run a shell command on this machine (off unless ARAX_ALLOW_SHELL=1).",
            self._run_shell, required=("command",)))

    # ---- running ---------------------------------------------------------
    ALTERNATES = {
        "web_get": ("web_get", "alternate source"),
        "remind": ("task_add", "file it as a task"),
        "task_add": ("remind", "set a reminder instead"),
    }

    def _clean_args(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Drop fields the tool does not declare, and turn numeric strings into numbers."""
        spec = self._specs.get(name)
        if spec is None:
            return dict(args)
        allowed = set(spec.required) | set(spec.optional) | {"amount"}
        cleaned: dict[str, Any] = {}
        for key, value in args.items():
            if key not in allowed:
                continue
            if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
                value = int(value.strip())
            cleaned[key] = value
        return cleaned

    def _alternate(self, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        """A different tool or route for the same goal, when the first one failed."""
        if name == "web_get":
            url = str(args.get("url", ""))
            if url and not url.startswith("https://r.jina.ai/"):
                return ("web_get", {"url": "https://r.jina.ai/" + url})
            return None
        if name == "remind":
            text = args.get("text") or args.get("when") or "reminder"
            return ("task_add", {"title": str(text)[:120]})
        if name == "task_add":
            title = args.get("title") or "task"
            return ("remind", {"text": str(title)[:120], "when": "in 24 hours"})
        return None

    def run(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run a tool, then climb the retry ladder before reporting failure."""
        args = dict(args or {})
        if name not in self._specs:  # nothing to climb: the tool does not exist
            return self._run_once(name, args)
        result = self._run_once(name, args)
        if result.get("ok") or result.get("needs_approval") or result.get("error") == "the owner denied this action":
            return result
        attempts: list[dict[str, Any]] = [{"tool": name, "error": result.get("error")}]
        cleaned = self._clean_args(name, args)
        if cleaned != args:
            retried = self._run_once(name, cleaned)
            attempts.append({"tool": name, "args": cleaned, "error": retried.get("error")})
            if retried.get("ok"):
                retried["attempts"] = attempts
                return retried
        alternate = self._alternate(name, args)
        if alternate:
            alt_name, alt_args = alternate
            swapped = self._run_once(alt_name, alt_args)
            attempts.append({"tool": alt_name, "args": alt_args, "error": swapped.get("error")})
            self.events.append("tool.alternate", tool=name, tried=alt_name, ok=bool(swapped.get("ok")))
            if swapped.get("ok"):
                swapped["attempts"] = attempts
                swapped["via_alternate"] = alt_name
                return swapped
        self.events.append("tool.gave_up", tool=name, attempts=len(attempts))
        return {"ok": False, "error": result.get("error"), "attempts": attempts,
                "tried": [a["tool"] for a in attempts]}

    def _run_once(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        spec = self._specs.get(name)
        if spec is None:
            self.events.append("tool.error", tool=name, error="unknown tool")
            return {"ok": False, "error": f"unknown tool: {name}"}
        self.events.append("tool.call", tool=name, args=args)
        amount = args.get("amount") if isinstance(args.get("amount"), (int, float)) else None
        request = self.gates.check(name, detail=args, amount=amount, low_risk=spec.low_risk)
        self.events.append("gate.check", tool=name, status=request.status, request_id=request.id)
        if request.status == "pending":
            self.events.append("gate.ask", tool=name, request_id=request.id)
            return {"ok": False, "needs_approval": True, "request_id": request.id, "tool": name}
        if request.status == "denied":
            self.events.append("gate.decision", tool=name, request_id=request.id, decision="denied")
            return {"ok": False, "error": "the owner denied this action"}
        return self.execute(name, args)

    def execute(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run a tool with no gate: only for an approval that was just granted."""
        args = dict(args or {})
        started = time.time()
        try:
            result = self.connectors.call(name, **args)
        except Exception as exc:  # noqa: BLE001 - reported to the model, never raised into the loop
            self.events.append("tool.error", tool=name, error=str(exc))
            self.audit.record("tool.error", {"tool": name, "error": str(exc)})
            return {"ok": False, "error": str(exc)}
        self.events.append("tool.result", tool=name, ok=True, ms=int((time.time() - started) * 1000),
                           result=result)
        self.audit.record("tool.result", {"tool": name, "ok": True})
        return {"ok": True, "result": result}

    # ---- builtins --------------------------------------------------------
    def _offset(self) -> datetime.timezone:
        try:
            minutes = int(os.environ.get("ARAX_UTC_OFFSET_MIN", "330"))
        except ValueError:
            minutes = 330
        return datetime.timezone(datetime.timedelta(minutes=minutes))

    def _delegate(self, task: str, worker_name: str = "worker", steps: str = "") -> dict[str, Any]:
        if self.workers is None or self.worker_runner is None:
            return {"ok": False, "error": "no worker registry available"}
        plan = [part.strip() for part in re.split(r"[|\n]", steps or "") if part.strip()]
        worker = self.workers.spawn(worker_name, task, self.worker_runner, chat_id=self.chat_id,
                                    steps=plan or None)
        self.last_worker_id = worker.id
        return {"ok": True, "worker": worker.name, "worker_id": worker.id, "status": worker.status,
                "steps": plan, "progress": worker.progress(),
                "note": "Bolo usko kaam mil gaya; har step ke baad main progress bata dunga."}

    def _worker_status(self, worker_id: str = "") -> dict[str, Any]:
        if self.workers is None:
            return {"ok": False, "error": "no worker registry available"}
        if worker_id:
            worker = self.workers.get(worker_id)
            if worker is None:
                return {"ok": False, "error": f"no worker {worker_id}"}
            return {"ok": True, "worker": worker.to_dict()}
        return {"ok": True, **self.workers.summary()}

    def _repo_root(self) -> str:
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def _suite(self) -> tuple[bool, str]:
        import subprocess
        proc = subprocess.run(["python3", "-m", "pytest", "-q"], cwd=self._repo_root(),
                              capture_output=True, text=True, timeout=300)
        tail = (proc.stdout or proc.stderr or "").strip().splitlines()[-6:]
        return proc.returncode == 0, "\n".join(tail)

    def _self_test(self) -> dict[str, Any]:
        ok, tail = self._suite()
        self.events.append("self.test", ok=ok)
        return {"ok": ok, "summary": tail}

    def _self_patch(self, path: str, content: str) -> dict[str, Any]:
        """Branch, write, test, adopt or roll back. Never touches .env or secrets."""
        import subprocess
        root = self._repo_root()
        target = os.path.abspath(os.path.join(root, path))
        if not target.startswith(root + os.sep) or os.path.basename(target).startswith(".env"):
            return {"ok": False, "error": "path must be inside the repo and not a secret file"}
        branch = "arax/self-%d" % int(time.time())
        run = lambda *a: subprocess.run(a, cwd=root, capture_output=True, text=True, timeout=300)
        run("git", "checkout", "-B", branch)
        existed = os.path.exists(target)
        backup = open(target, encoding="utf-8").read() if existed else None
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(content)
        ok, tail = self._suite()
        if ok:
            run("git", "add", path)
            run("git", "commit", "-m", "arax self-repair: %s" % path)
            self.events.append("self.patch", path=path, adopted=True, branch=branch)
            return {"ok": True, "adopted": True, "branch": branch, "summary": tail}
        if backup is None:
            if os.path.exists(target):
                os.remove(target)
        else:
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(backup)
        if existed:
            run("git", "checkout", "--", path)
        run("git", "checkout", "-")
        run("git", "branch", "-D", branch)
        self.events.append("self.patch", path=path, adopted=False, summary=tail)
        return {"ok": False, "adopted": False, "rolled_back": True, "summary": tail}

    def _now(self) -> dict[str, Any]:
        now = datetime.datetime.now(self._offset())
        return {"local": now.strftime("%Y-%m-%dT%H:%M:%S %Z").strip(),
                "iso": now.isoformat(), "epoch": time.time(),
                "utc_offset_minutes": int(now.utcoffset().total_seconds() // 60)}

    def _parse_when(self, when: str) -> float:
        raw = (when or "").strip()
        for fmt in ("%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.datetime.strptime(raw, fmt).replace(tzinfo=self._offset()).timestamp()
            except ValueError:
                continue
        match = re.fullmatch(r"(\d{1,2}):(\d{2})", raw)
        if match:
            now = datetime.datetime.now(self._offset())
            at = now.replace(hour=int(match.group(1)), minute=int(match.group(2)), second=0, microsecond=0)
            if at <= now:
                at += datetime.timedelta(days=1)
            return at.timestamp()
        raise ValueError("when must be 'YYYY-MM-DDTHH:MM' or 'HH:MM' in local time")

    _RELATIVE = re.compile(
        r"(\d{1,3})\s*(minute|min|mins|mint|hour|hr|hours|ghanta|ghante)\b", re.IGNORECASE)

    def _relative_seconds(self, text: str) -> int | None:
        """'3 minute baad' / 'in 2 hours' -> seconds from now."""
        match = self._RELATIVE.search(text or "")
        if not match:
            return None
        amount = int(match.group(1))
        unit = match.group(2).lower()
        return amount * (3600 if unit.startswith(("hour", "hr", "ghant")) else 60)

    _CLOCK = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(?:baje|bje)\b", re.IGNORECASE)

    def _clock_from_words(self, text: str) -> float | None:
        """Read the owner's own words: 'kal subah 9 baje', 'aaj 7:30 baje', 'raat 10 baje'."""
        low = (text or "").lower()
        match = self._CLOCK.search(low)
        if not match:
            return None
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        if hour > 23 or minute > 59:
            return None
        now = datetime.datetime.now(self._offset())
        day = now
        if "parso" in low:
            day = now + datetime.timedelta(days=2)
        elif "kal" in low:
            day = now + datetime.timedelta(days=1)
        evening = any(w in low for w in ("sham", "shaam", "raat", "evening", "dopahar", "afternoon"))
        morning = any(w in low for w in ("subah", "savere", "morning"))
        if hour <= 12:
            if evening and hour < 12:
                hour += 12
            elif morning and hour == 12:
                hour = 0
        at = day.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if "kal" not in low and "parso" not in low and at <= now:
            at += datetime.timedelta(days=1)
        return at.timestamp()

    def _remind(self, text: str, when: str) -> dict[str, Any]:
        if self.scheduler is None:
            return {"ok": False, "error": "no scheduler available"}
        if self.chat_id is None:
            return {"ok": False, "error": "no chat to remind (only the Telegram channel can deliver)"}
        # The owner's own words win over the model's guess: it rounds "kal subah 9 baje" to
        # "in 12 hours" and lands at the wrong hour.
        from_words = self._clock_from_words(self.user_text)
        relative = self._relative_seconds(self.user_text) or self._relative_seconds(when)
        if from_words is not None:
            at = from_words
        elif relative:
            at = time.time() + relative
        else:
            try:
                at = self._parse_when(when)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
        if at <= time.time():
            return {"ok": False, "error": "that time is in the past"}
        for existing in (self.scheduler.list_all() if self.scheduler else []):
            if existing.get("action") != "remind":
                continue
            payload = existing.get("payload") or {}
            if payload.get("text") == text and abs(float(existing.get("run_at") or 0) - at) < 60:
                return {"ok": True, "schedule_id": existing["id"], "duplicate": True,
                        "fires_at": datetime.datetime.fromtimestamp(at, self._offset()).strftime("%Y-%m-%d %H:%M")}
        sched = self.scheduler.once(f"remind: {text[:40]}", at, "remind",
                                    {"chat": int(self.chat_id), "text": text})
        self.events.append("remind.set", schedule_id=sched.id, asked=when, epoch=at, text=text[:200],
                           source=("owner words" if from_words is not None else
                                   "relative" if relative else "model time"))
        local = datetime.datetime.fromtimestamp(at, self._offset())
        return {"ok": True, "schedule_id": sched.id,
                "fires_at": local.strftime("%Y-%m-%d %H:%M"),
                "in_seconds": int(at - time.time())}

    def _recall(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        if self.memory is None:
            return []
        try:
            limit = max(1, min(20, int(limit)))
        except (TypeError, ValueError):
            limit = 5
        return [{"text": f["text"], "category": f.get("category", "")}
                for f in self.memory.recall(query, limit=limit)]

    def _remember(self, text: str, category: str = "knowledge") -> dict[str, Any]:
        if self.memory is None:
            raise RuntimeError("memory is not wired")
        fact = self.memory.remember(text, category=category)
        self.events.append("change", what="memory.saved", fact_id=fact["id"])
        return {"id": fact["id"], "category": category}

    def _task_add(self, title: str, due_in_hours: float | None = None) -> dict[str, Any]:
        if self.ledger is None:
            raise RuntimeError("ledger is not wired")
        due = time.time() + float(due_in_hours) * 3600 if due_in_hours not in (None, "") else None
        twins = self.ledger.similar(title)
        task = self.ledger.add(title, due=due)
        self.events.append("task.filed", task=task.id, title=title,
                           similar=[t.id for t in twins])
        self.audit.record("task.filed", {"task": task.id, "title": title})
        return {"task": task.id, "similar_open_tasks": [t.summary() for t in twins]}

    def _task_list(self) -> list[dict[str, Any]]:
        if self.ledger is None:
            return []
        return [t.summary() for t in self.ledger.open_tasks()]

    def _task_done(self, task_id: str, evidence: str) -> dict[str, Any]:
        if self.ledger is None:
            raise RuntimeError("ledger is not wired")
        task = self.ledger.set_status(task_id, "done", close_evidence=evidence)
        self.events.append("task.done", task=task_id, evidence=evidence)
        self.audit.record("task.done", {"task": task_id, "evidence": evidence})
        return task.summary()

    def _schedule_list(self) -> list[dict[str, Any]]:
        if self.scheduler is None:
            return []
        return self.scheduler.list_all()

    def _memory_stats(self) -> dict[str, int]:
        if self.memory is None:
            return {"total": 0, "alive": 0, "expired": 0}
        return self.memory.stats()

    def _audit_verify(self) -> dict[str, Any]:
        ok, bad = self.audit.verify()
        return {"ok": ok, "first_bad_seq": bad, **self.audit.stats()}

    def allowed_hosts(self) -> set[str]:
        """Only hosts he named, hosts Arax has saved, and the tools' own sources. No invention."""
        hosts = set(BASE_HOSTS) | hosts_in(self.user_text)
        for fact in getattr(self.memory, "_facts", []) or []:
            hosts |= hosts_in(str(fact.get("text", "")))
        return hosts

    def _web_get(self, url: str) -> dict[str, Any]:
        if not str(url).startswith(("http://", "https://")):
            url = "https://" + str(url).lstrip("/")  # a bare domain is a URL too
        host = (urlparse(url).hostname or "").lower()
        if host and host not in self.allowed_hosts() and not host.endswith(".jina.ai"):
            raise RuntimeError(f"unknown host: {host} — bolo kaunsa URL, main guess nahi karunga")
        if self.egress is not None and not self.egress.is_allowed(url):
            raise PermissionError(f"egress blocked by the allowlist: {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "arax/0.1"}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                raw = resp.read(MAX_WEB_BYTES)
                status = resp.status
        except urllib.error.HTTPError as exc:
            # Say what the server said, so the answer can be specific instead of "fetch failed".
            hint = exc.headers.get("x-vercel-error") if exc.headers else None
            try:
                body = exc.read(300).decode("utf-8", "replace").strip().splitlines()[0][:120]
            except Exception:  # noqa: BLE001
                body = ""
            reason = {402: "site 402 Payment Required de raha hai (hosting side pe deployment disabled)",
                      403: "site 403 de raha hai (access blocked)",
                      404: "site 404 de raha hai (page nahi mila)",
                      500: "site 500 de raha hai (server error)",
                      502: "site 502 de raha hai (bad gateway)",
                      503: "site 503 de raha hai (service unavailable)"}.get(
                          exc.code, f"site HTTP {exc.code} de raha hai")
            raise RuntimeError(f"{reason} [{url}]" + (f" ({hint})" if hint else "") + (f": {body}" if body else "")) from exc
        text = _to_metric(raw.decode("utf-8", "replace"))
        return {"url": url, "status": status, "text": text[:MAX_WEB_BYTES]}

    def _weather(self, city: str) -> dict[str, Any]:
        """Metric only: wttr.in with &m returns Celsius, and the numbers are parsed, not guessed."""
        place = str(city or "").strip().replace(" ", "+")
        url = f"https://wttr.in/{place}?format=%C+%t+%w+%h&m"
        result = self._web_get(url)
        text = (result.get("text") or "").strip().splitlines()[0] if result.get("text") else ""
        temp = re.search(r"(-?\d+)\s*°?C", text)
        out: dict[str, Any] = {"city": city, "raw": text, "source": "wttr.in", "unit": "C"}
        if temp:
            out["temp_c"] = int(temp.group(1))
        return out

    def _write_file(self, path: str, content: str) -> dict[str, Any]:
        target = os.path.abspath(os.path.expanduser(path))
        root = os.path.abspath(os.path.join(self.home, "workspace"))
        if not (target == root or target.startswith(root + os.sep)):
            raise PermissionError(f"write_file stays inside {root}: {target}")
        if len(content) > MAX_FILE_BYTES:
            raise ValueError(f"content over {MAX_FILE_BYTES} bytes")
        os.makedirs(os.path.dirname(target) or root, exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(content)
        self.events.append("change", what="file.written", path=target, bytes=len(content))
        return {"path": target, "bytes": len(content)}

    def _run_shell(self, command: str) -> dict[str, Any]:
        if not self.allow_shell:
            raise PermissionError("run_shell is off: set ARAX_ALLOW_SHELL=1 to enable it")
        try:
            done = subprocess.run(command, shell=True, capture_output=True, text=True,
                                  timeout=MAX_SHELL_SECONDS)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"command timed out after {MAX_SHELL_SECONDS}s") from exc
        self.events.append("change", what="shell.ran", command=command[:200], exit=done.returncode)
        return {"exit": done.returncode, "stdout": done.stdout[-4000:], "stderr": done.stderr[-2000:]}
