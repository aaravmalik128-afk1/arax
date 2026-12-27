"""Tool registry: every capability the model can use, declared once with a schema.

Each tool is registered on the connector registry (schema validation plus
bounded retries) and routed through the approval gate before it runs. Reads
run straight away; anything that writes, sends, or spends waits for a yes.

Adding a tool means one register() call: the prompt, the gate, the audit log
and the observation stream all pick it up from there.
"""

from __future__ import annotations


import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

# Tools whose worst case is reading Arax's own state or a public page, plus the
# three that only write to Arax's own ledger and memory. Anything that touches
# the file system, a shell or money needs an approval.
LOW_RISK_DEFAULT = ("now", "recall", "remember", "task_add", "task_done", "task_list",
                    "schedule_list", "memory_stats", "audit_verify", "web_get")

MAX_FILE_BYTES = 200_000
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
            "memory_stats", "How many facts are saved, alive and expired.", self._memory_stats, low_risk=True))
        self.register(ToolSpec(
            "audit_verify", "Re-verify the audit hash chain.", self._audit_verify, low_risk=True))
        self.register(ToolSpec(
            "web_get", "Fetch a public web page as text.", self._web_get,
            required=("url",), low_risk=True))
        self.register(ToolSpec(
            "write_file", "Write a text file inside the Arax workspace.", self._write_file,
            required=("path", "content")))
        self.register(ToolSpec(
            "run_shell", "Run a shell command on this machine (off unless ARAX_ALLOW_SHELL=1).",
            self._run_shell, required=("command",)))

    # ---- running ---------------------------------------------------------
    def run(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(args or {})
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
    def _now(self) -> dict[str, Any]:
        return {"iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "epoch": time.time()}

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

    def _web_get(self, url: str) -> dict[str, Any]:
        if not str(url).startswith(("http://", "https://")):
            raise ValueError("url must start with http:// or https://")
        if self.egress is not None and not self.egress.is_allowed(url):
            raise PermissionError(f"egress blocked by the allowlist: {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "arax/0.1"}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read(MAX_WEB_BYTES)
                status = resp.status
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code} for {url}") from exc
        text = raw.decode("utf-8", "replace")
        return {"url": url, "status": status, "text": text[:MAX_WEB_BYTES]}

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
