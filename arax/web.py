"""Self-observation page: a static HTML view of the event stream, served on loopback.

Three routes: / (the page, refreshes itself), /events.json and /status.json.
It binds 127.0.0.1 by default because the stream holds the owner's own activity.
"""

from __future__ import annotations

import html
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="{refresh}">
<title>Arax - what it is doing</title>
<style>
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 28px 20px 60px; background: #0f1115; color: #e8eaed;
  font: 15px/1.5 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
main {{ max-width: 980px; margin: 0 auto; }}
h1 {{ font-size: 21px; margin: 0 0 4px; font-weight: 600; letter-spacing: .2px; }}
.sub {{ color: #9aa0a6; font-size: 13px; margin-bottom: 22px; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 26px; }}
.card {{ background: #171a21; border: 1px solid #232833; border-radius: 10px; padding: 12px 14px; }}
.card .k {{ color: #9aa0a6; font-size: 12px; text-transform: uppercase; letter-spacing: .6px; }}
.card .v {{ font-size: 20px; margin-top: 4px; font-variant-numeric: tabular-nums; }}
table {{ width: 100%; border-collapse: collapse; background: #171a21; border: 1px solid #232833; border-radius: 10px; overflow: hidden; }}
th, td {{ text-align: left; padding: 9px 12px; border-bottom: 1px solid #232833; vertical-align: top; }}
th {{ color: #9aa0a6; font-size: 12px; text-transform: uppercase; letter-spacing: .5px; font-weight: 500; }}
tr:last-child td {{ border-bottom: none; }}
td.t {{ color: #9aa0a6; white-space: nowrap; font-variant-numeric: tabular-nums; width: 74px; }}
td.k {{ white-space: nowrap; width: 150px; }}
td.d {{ color: #c7cbd1; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; word-break: break-word; }}
.pill {{ display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 12px; border: 1px solid transparent; }}
.ok {{ background: #12261a; color: #7ee2a8; border-color: #1d3b28; }}
.warn {{ background: #2a2412; color: #f2cc60; border-color: #3d3418; }}
.bad {{ background: #2a1618; color: #f28b82; border-color: #3d1f22; }}
.info {{ background: #141f2b; color: #8ab4f8; border-color: #1d2f42; }}
.empty {{ color: #9aa0a6; padding: 18px; text-align: center; }}
footer {{ color: #5f6368; font-size: 12px; margin-top: 18px; }}
@media (max-width: 620px) {{
  body {{ padding: 18px 12px 40px; }}
  .cards {{ grid-template-columns: repeat(2, 1fr); }}
  table, tbody, tr, td {{ display: block; width: 100%; }}
  thead {{ display: none; }}
  tr {{ padding: 10px 12px; border-bottom: 1px solid #232833; }}
  tr:last-child {{ border-bottom: none; }}
  td {{ border: none; padding: 0; }}
  td.t {{ display: inline; width: auto; margin-right: 8px; }}
  td.k {{ display: inline; width: auto; }}
  td.d {{ margin-top: 6px; font-size: 12px; }}
}}
</style>
</head>
<body><main>
<h1>Arax</h1>
<div class="sub">{home} &middot; updated {updated} &middot; refresh every {refresh}s</div>
<div class="cards">{cards}</div>
<table>
<thead><tr><th>Time</th><th>Event</th><th>Detail</th></tr></thead>
<tbody>{rows}</tbody>
</table>
<footer>events.jsonl in the Arax state directory is the source of truth; this page only renders it.</footer>
</main></body></html>
"""

GOOD = {"tool.result", "task.done", "schedule.ran", "gate.decision", "message.out", "heartbeat"}
BAD = {"error", "tool.error", "model.error", "schedule.failed", "message.refused"}
WARN = {"gate.ask", "router.fallback", "tool.call"}


def _pill(kind: str) -> str:
    css = "ok" if kind in GOOD else "bad" if kind in BAD else "warn" if kind in WARN else "info"
    return f'<span class="pill {css}">{html.escape(kind)}</span>'


def _detail(event: dict[str, Any]) -> str:
    skip = {"id", "ts", "kind", "actor"}
    parts = []
    for key, value in event.items():
        if key in skip:
            continue
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        parts.append(f"{key}={text[:220]}")
    return html.escape(" | ".join(parts))


def render_page(agent: Any, limit: int = 60, refresh: int = 10) -> str:
    status = agent.status()
    events = agent.observe(limit)
    rows = []
    for event in reversed(events):
        stamp = time.strftime("%H:%M:%S", time.localtime(event.get("ts", 0)))
        rows.append(
            f'<tr><td class="t">{stamp}</td><td class="k">{_pill(str(event.get("kind", "?")))}</td>'
            f'<td class="d">{_detail(event)}</td></tr>'
        )
    if not rows:
        rows.append('<tr><td colspan="3" class="empty">No events yet. Send the bot a message.</td></tr>')
    counts = status["tasks"]
    open_tasks = counts.get("open", 0)
    cards = [
        ("Open tasks", open_tasks),
        ("Waiting approval", len(status["pending_approvals"])),
        ("Events today", status["events"]["events_today"]),
        ("Spend today", f'{status["spend"]["today"]:g} / {status["spend"]["limit"]:g}'),
        ("Audit chain", "ok" if status["audit"]["ok"] else "broken"),
        ("Model", ", ".join(p["provider"] for p in status["providers"] if p["key_set"]) or "no key"),
    ]
    card_html = "".join(
        f'<div class="card"><div class="k">{html.escape(str(k))}</div><div class="v">{html.escape(str(v))}</div></div>'
        for k, v in cards
    )
    return PAGE.format(home=html.escape(status["home"]), updated=time.strftime("%H:%M:%S"),
                       refresh=refresh, cards=card_html, rows="".join(rows))


def make_handler(agent: Any, limit: int = 60, refresh: int = 10) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                body = render_page(agent, limit=limit, refresh=refresh).encode("utf-8")
                ctype = "text/html; charset=utf-8"
            elif path == "/events.json":
                body = json.dumps(agent.observe(limit), ensure_ascii=False, default=str).encode("utf-8")
                ctype = "application/json"
            elif path == "/status.json":
                body = json.dumps(agent.status(), ensure_ascii=False, default=str).encode("utf-8")
                ctype = "application/json"
            else:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"not found")
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return Handler


def serve(agent: Any, host: str = "127.0.0.1", port: int = 8787, limit: int = 60,
          refresh: int = 10, block: bool = True) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(agent, limit=limit, refresh=refresh))
    if block:
        server.serve_forever()
    else:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
