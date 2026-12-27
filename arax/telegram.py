"""Telegram channel: long polling over the plain HTTPS API, standard library only.

The bot token comes from the environment at start time, never from the repo.
Messages are handled per chat in order, one worker per chat, and a worker that
dies is revived, so one bad message cannot stop the bot.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable

DEFAULT_API = "https://api.telegram.org"
JOB_TIMEOUT_SECONDS = 120
WATCHDOG_INTERVAL_SECONDS = 30


class TelegramError(RuntimeError):
    pass


class TelegramBot:
    def __init__(self, token: str, api_base: str = DEFAULT_API,
                 transport: Callable[..., dict[str, Any]] | None = None,
                 audit: Any = None, events: Any = None):
        if not token:
            raise TelegramError("no Telegram token: set ARAX_TELEGRAM_TOKEN in .env")
        self.token = token
        self.api_base = api_base.rstrip("/")
        self._transport = transport
        self.audit = audit
        self.events = events
        self._stop = threading.Event()
        self._queues: dict[int, queue.Queue] = {}
        self._workers: dict[int, threading.Thread] = {}

    # ---- raw API ---------------------------------------------------------
    def _call(self, method: str, payload: dict[str, Any]) -> Any:
        url = f"{self.api_base}/bot{self.token}/{method}"
        if self._transport is not None:
            body = self._transport(url, payload)
        else:
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=40) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                raise TelegramError(f"telegram http {exc.code}: {exc.read().decode('utf-8', 'replace')[:200]}") from exc
            except Exception as exc:  # noqa: BLE001 - network failures are reported, not raised raw
                raise TelegramError(f"telegram request failed: {exc}") from exc
        if isinstance(body, dict) and body.get("ok") is False:
            raise TelegramError(f"telegram api error: {body.get('description')}")
        return body.get("result") if isinstance(body, dict) else body

    def get_me(self) -> dict[str, Any]:
        return self._call("getMe", {})

    def poll(self, offset: int | None = None, timeout: int = 25) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"timeout": timeout}
        if offset is not None:
            payload["offset"] = offset
        return self._call("getUpdates", payload) or []

    def send(self, chat_id: int, text: str, reply_to: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"chat_id": chat_id, "text": text[:4000]}
        if reply_to:
            payload["reply_to_message_id"] = reply_to
        return self._call("sendMessage", payload)

    def typing(self, chat_id: int) -> None:
        try:
            self._call("sendChatAction", {"chat_id": chat_id, "action": "typing"})
        except Exception:  # noqa: BLE001 - cosmetic only
            pass

    @staticmethod
    def extract_messages(updates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Flatten updates into {chat_id, text, update_id, message_id} dicts."""
        out: list[dict[str, Any]] = []
        for upd in updates or []:
            msg = upd.get("message") or upd.get("edited_message") or {}
            chat_id = (msg.get("chat") or {}).get("id")
            text = msg.get("text") or msg.get("caption") or ""
            if chat_id is None or not text:
                continue
            out.append({
                "chat_id": int(chat_id),
                "text": text,
                "update_id": int(upd.get("update_id", 0)),
                "message_id": msg.get("message_id"),
            })
        return out

    def skip_backlog(self) -> int | None:
        """On boot, move the offset past old updates so a restart does not answer them twice."""
        try:
            updates = self.poll(offset=-1, timeout=0)
            ids = [int(u.get("update_id", 0)) for u in updates if u.get("update_id")]
            if ids:
                return max(ids) + 1
        except Exception:  # noqa: BLE001 - best effort only
            pass
        return None

    # ---- loop ------------------------------------------------------------
    def handle_one(self, chat_id: int, text: str, message_id: Any,
                   handler: Callable[[int, str], str]) -> str:
        """Run one message through the handler with typing kept alive, then reply."""
        stop = threading.Event()

        def keep_typing() -> None:
            while not stop.wait(4.5):
                self.typing(chat_id)

        threading.Thread(target=keep_typing, daemon=True).start()
        box: dict[str, str] = {}

        def run() -> None:
            try:
                box["reply"] = handler(chat_id, text)
            except Exception as exc:  # noqa: BLE001 - the chat must get an answer, not a traceback
                box["error"] = str(exc)
                self._record("telegram.handler_error", {"chat": chat_id, "error": str(exc)})

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(timeout=JOB_TIMEOUT_SECONDS)
        stop.set()
        if worker.is_alive():
            reply = (f"ye message {JOB_TIMEOUT_SECONDS} second me pura nahi hua, "
                     "chhod diya - dobara bhejo to phir try karta hu")
            self._record("telegram.job_timeout", {"chat": chat_id})
        else:
            reply = box.get("reply") or ""
        if reply:
            try:
                self.send(chat_id, reply, reply_to=message_id)
                self._record("telegram.replied", {"chat": chat_id, "chars": len(reply)})
            except Exception as exc:  # noqa: BLE001 - a failed send must not kill the worker
                self._record("telegram.send_error", {"chat": chat_id, "error": str(exc)})
        return reply

    def _record(self, action: str, detail: dict[str, Any]) -> None:
        if self.audit is not None:
            self.audit.record(action, detail)
        if self.events is not None:
            self.events.append(action, **detail)

    def _drain(self, chat_id: int, handler: Callable[[int, str], str]) -> None:
        q = self._queues[chat_id]
        while not self._stop.is_set():
            try:
                item = q.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                self.handle_one(chat_id, item["text"], item.get("message_id"), handler)
            except Exception as exc:  # noqa: BLE001 - a worker must never die
                self._record("telegram.worker_error", {"chat": chat_id, "error": str(exc)})
            finally:
                q.task_done()

    def _watchdog(self, handler: Callable[[int, str], str]) -> None:
        while not self._stop.wait(WATCHDOG_INTERVAL_SECONDS):
            for chat_id in list(self._queues):
                worker = self._workers.get(chat_id)
                if worker is not None and worker.is_alive():
                    continue
                worker = threading.Thread(target=self._drain, args=(chat_id, handler), daemon=True)
                worker.start()
                self._workers[chat_id] = worker
                self._record("telegram.worker_revived", {"chat": chat_id})

    def run_forever(self, handler: Callable[[int, str], str]) -> None:
        offset = self.skip_backlog()
        threading.Thread(target=self._watchdog, args=(handler,), daemon=True).start()
        self._record("telegram.started", {})
        while not self._stop.is_set():
            try:
                updates = self.poll(offset=offset)
            except Exception as exc:  # noqa: BLE001 - never stop polling on one error
                self._record("telegram.poll_error", {"error": str(exc)})
                time.sleep(3)
                continue
            for msg in self.extract_messages(updates):
                offset = msg["update_id"] + 1
                chat_id = msg["chat_id"]
                if chat_id not in self._queues:
                    self._queues[chat_id] = queue.Queue()
                worker = self._workers.get(chat_id)
                if worker is None or not worker.is_alive():
                    worker = threading.Thread(target=self._drain, args=(chat_id, handler), daemon=True)
                    worker.start()
                    self._workers[chat_id] = worker
                self._queues[chat_id].put(msg)

    def stop(self) -> None:
        self._stop.set()
