"""One event stream: what Arax is doing, which tools it used, what changed, what failed.

Every event is one JSON line in state/events.jsonl, so the stream survives a
crash, can be tailed with plain tools, and feeds the HTML observation page.
Values that look like secrets are scrubbed before they are written.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from typing import Any

SECRET_KEY = re.compile(r"(api[_-]?key|token|secret|password|passphrase|authorization|bearer)", re.I)
# Token *counts* are not secrets: keep them so the page can show what a call cost.
COUNTER_KEY = re.compile(r"(tokens|token_count)$", re.I)
SECRET_VALUE = re.compile(r"\b(sk-[A-Za-z0-9_\-]{8,}|gsk_[A-Za-z0-9]{8,}|nvapi-[A-Za-z0-9_\-]{8,}|\d{8,10}:[A-Za-z0-9_\-]{30,})\b")

# Kinds the page and the CLI group by. Free-form kinds are allowed too.
KINDS = (
    "agent.start", "agent.stop", "heartbeat", "message.in", "message.out",
    "model.call", "model.error", "router.fallback", "tool.call", "tool.result",
    "tool.error", "gate.ask", "gate.decision", "task.filed", "task.done",
    "schedule.ran", "schedule.failed", "change", "error", "note",
)


def scrub(value: Any) -> Any:
    """Strip secret-looking keys and values from anything headed for the log."""
    if isinstance(value, dict):
        return {
            k: ("***" if SECRET_KEY.search(str(k)) and not COUNTER_KEY.search(str(k)) else scrub(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    if isinstance(value, str):
        return SECRET_VALUE.sub("***", value)
    return value


class EventStream:
    """Append-only JSONL event log with a bounded in-memory tail."""

    def __init__(self, path: str = "arax_events.jsonl", keep: int = 2000):
        self.path = path
        self.keep = keep
        self._lock = threading.Lock()
        self._recent: list[dict[str, Any]] = []
        self._load_tail()

    def _load_tail(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                lines = fh.readlines()[-self.keep:]
        except OSError:
            return
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                self._recent.append(json.loads(line))
            except ValueError:
                continue

    def append(self, kind: str, actor: str = "arax", **fields: Any) -> dict[str, Any]:
        event = {
            "id": uuid.uuid4().hex[:12],
            "ts": time.time(),
            "kind": kind,
            "actor": actor,
            **scrub(fields),
        }
        line = json.dumps(event, ensure_ascii=False, default=str)
        with self._lock:
            directory = os.path.dirname(self.path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            self._recent.append(event)
            if len(self._recent) > self.keep:
                self._recent = self._recent[-self.keep:]
        return event

    def tail(self, n: int = 50, kind: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            rows = list(self._recent)
        if kind:
            rows = [e for e in rows if e.get("kind") == kind or str(e.get("kind", "")).startswith(kind)]
        return rows[-n:]

    def since(self, ts: float) -> list[dict[str, Any]]:
        with self._lock:
            return [e for e in self._recent if e.get("ts", 0) >= ts]

    def counts(self, window_seconds: float = 86400) -> dict[str, int]:
        cutoff = time.time() - window_seconds
        out: dict[str, int] = {}
        for event in self.since(cutoff):
            kind = str(event.get("kind", "?"))
            out[kind] = out.get(kind, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def summary(self) -> dict[str, Any]:
        rows = self.tail(500)
        errors = [e for e in rows if e.get("kind") in ("error", "tool.error", "model.error", "schedule.failed")]
        tools = sorted({str(e.get("tool")) for e in rows if e.get("kind") in ("tool.call", "tool.result") and e.get("tool")})
        changes = [e for e in rows if e.get("kind") == "change"]
        return {
            "events_today": sum(self.counts().values()),
            "counts": self.counts(),
            "last_error": errors[-1] if errors else None,
            "tools_used": tools,
            "changes": changes[-5:],
            "last_event_at": rows[-1]["ts"] if rows else None,
        }
