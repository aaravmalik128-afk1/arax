"""Worker registry: the chat agent is the front desk, background workers do the work.

A worker is one delegated job with a name, the task it was given, the state it is in
(queued, running, done, failed), when it last changed, and the result or the error.
The chat agent can hold several at once, look at any of them with worker_status, and
is told when one finishes so it can report progress without being asked.

The registry is a file on disk so a restart does not forget what was handed off.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

STATES = ("queued", "running", "done", "failed")


@dataclass
class Worker:
    id: str
    name: str
    task: str
    status: str = "queued"
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    result: str = ""
    error: str = ""
    chat_id: int | None = None
    steps: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "Worker":
        worker = Worker(id=raw["id"], name=raw.get("name", "worker"), task=raw.get("task", ""))
        for key, value in raw.items():
            if hasattr(worker, key):
                setattr(worker, key, value)
        return worker

    def progress(self) -> str:
        if not self.steps:
            return ""
        done = sum(1 for s in self.steps if s.get("status") == "done")
        return f"{done}/{len(self.steps)} steps"

    def line(self) -> str:
        age = int(time.time() - self.created)
        tail = (self.result or self.error or "")[:120]
        return f"{self.name} [{self.status}] {age}s: {self.task[:80]}" + (f" -> {tail}" if tail else "")


class WorkerRegistry:
    def __init__(self, store_path: str, notify: Callable[[str], None] | None = None,
                 events: Any | None = None):
        self.store_path = store_path
        self.notify = notify
        self.events = events
        self._lock = threading.Lock()
        self._items: dict[str, Worker] = {}
        self._load()

    # ---- storage ---------------------------------------------------------
    def _load(self) -> None:
        if not os.path.exists(self.store_path):
            return
        try:
            with open(self.store_path, "r", encoding="utf-8") as fh:
                for raw in json.load(fh):
                    worker = Worker.from_dict(raw)
                    self._items[worker.id] = worker
        except (OSError, ValueError):
            self._items = {}

    def _save(self) -> None:
        tmp = self.store_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump([w.to_dict() for w in self._items.values()], fh, ensure_ascii=False, indent=1)
        os.replace(tmp, self.store_path)

    # ---- lifecycle -------------------------------------------------------
    def spawn(self, name: str, task: str, run: Callable[[str], str], chat_id: int | None = None,
              steps: list[str] | None = None) -> Worker:
        """Register a worker and start it. With steps, it works through them one at a time."""
        worker = Worker(id=uuid.uuid4().hex[:10], name=name or "worker", task=task, chat_id=chat_id,
                        steps=[{"title": s, "status": "todo"} for s in (steps or [])])
        with self._lock:
            self._items[worker.id] = worker
            self._save()

        def body() -> None:
            self._set(worker.id, status="running")
            try:
                if steps:
                    done: list[str] = []
                    for index, title in enumerate(steps, 1):
                        self._step(worker.id, index - 1, "running")
                        piece = run(title)
                        done.append(str(piece))
                        self._step(worker.id, index - 1, "done", str(piece)[:400])
                        if self.notify:
                            self.notify(f"{worker.name} {index}/{len(steps)} ho gaya: {title} -> {str(piece)[:220]}")
                    result = "\n".join(done)
                else:
                    result = run(task)
                self._set(worker.id, status="done", result=str(result)[:2000])
            except Exception as exc:  # noqa: BLE001 - a worker crash is a failed worker, not a crash
                self._set(worker.id, status="failed", error=str(exc)[:500])
            finished = self._items[worker.id]
            if self.events:
                self.events.append("worker.done", worker=worker.id, name=worker.name,
                                   status=finished.status, chars=len(finished.result))
            if self.notify:
                head = "Ho gaya" if finished.status == "done" else "Fail ho gaya"
                detail = finished.result if finished.status == "done" else finished.error
                self.notify(f"{head} ({finished.name}): {detail[:400]}")

        threading.Thread(target=body, daemon=True).start()
        if self.events:
            self.events.append("worker.spawn", worker=worker.id, name=worker.name, task=task[:200])
        return worker

    def _step(self, worker_id: str, index: int, status: str, note: str = "") -> None:
        with self._lock:
            worker = self._items[worker_id]
            if index < len(worker.steps):
                worker.steps[index]["status"] = status
                if note:
                    worker.steps[index]["note"] = note
            worker.updated = time.time()
            self._save()
            if self.events:
                self.events.append("worker.step", worker=worker.id, index=index, status=status,
                                   title=worker.steps[index]["title"] if index < len(worker.steps) else "")

    def _set(self, worker_id: str, **changes: Any) -> Worker:
        with self._lock:
            worker = self._items[worker_id]
            for key, value in changes.items():
                setattr(worker, key, value)
            worker.updated = time.time()
            self._save()
            return worker

    # ---- reading ---------------------------------------------------------
    def get(self, worker_id: str) -> Worker | None:
        self._load()
        return self._items.get(worker_id)

    def list(self, status: str | None = None) -> list[Worker]:
        self._load()
        workers = sorted(self._items.values(), key=lambda w: w.created, reverse=True)
        return [w for w in workers if status is None or w.status == status]

    def summary(self) -> dict[str, Any]:
        workers = self.list()
        counts = {state: sum(1 for w in workers if w.status == state) for state in STATES}
        return {"counts": counts, "workers": [w.line() for w in workers[:20]]}

    def running(self) -> list[Worker]:
        return self.list("running")
