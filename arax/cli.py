"""Arax command line: run it, inspect it, approve it.

    python3 -m arax status            what Arax sees right now
    python3 -m arax start             scheduler + Telegram long polling
    python3 -m arax chat "text"       one turn, printed to the terminal
    python3 -m arax observe           the event stream, newest last
    python3 -m arax serve             the observation page on 127.0.0.1:8787
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from .agent import AraxAgent


def _out(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=1, default=str))


def _kv(pairs: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for pair in pairs:
        if "=" in pair:
            key, value = pair.split("=", 1)
            out[key] = value
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arax", description="Arax: a small self-hosted personal agent")
    parser.add_argument("--home", default=None, help="state directory (default: $ARAX_HOME or ~/.arax)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="tasks, schedules, approvals, providers, audit")
    sub.add_parser("doctor", help="check keys, state directory and audit chain")

    task = sub.add_parser("task", help="durable task ledger")
    tsub = task.add_subparsers(dest="tcmd", required=True)
    tadd = tsub.add_parser("add")
    tadd.add_argument("title")
    tadd.add_argument("--due-in-hours", type=float, default=None)
    tsub.add_parser("list")
    tnote = tsub.add_parser("note")
    tnote.add_argument("task_id")
    tnote.add_argument("text")
    tdone = tsub.add_parser("done")
    tdone.add_argument("task_id")
    tdone.add_argument("evidence", nargs="?", default="closed from the cli")

    sched = sub.add_parser("sched", help="background schedules")
    ssub = sched.add_subparsers(dest="scmd", required=True)
    severy = ssub.add_parser("every")
    severy.add_argument("name")
    severy.add_argument("seconds", type=float)
    severy.add_argument("action")
    ssub.add_parser("list")
    ssub.add_parser("tick")

    ask = sub.add_parser("ask", help="open an approval request for an action")
    ask.add_argument("action")
    ask.add_argument("detail", nargs="*", default=[])
    ask.add_argument("--amount", type=float, default=None)
    for name in ("approve", "deny"):
        cmd = sub.add_parser(name, help=f"{name} a pending request")
        cmd.add_argument("request_id")

    remember = sub.add_parser("remember")
    remember.add_argument("text")
    remember.add_argument("--category", default="knowledge")
    recall = sub.add_parser("recall")
    recall.add_argument("query")
    recall.add_argument("--limit", type=int, default=5)

    audit = sub.add_parser("audit")
    asub = audit.add_subparsers(dest="acmd", required=True)
    asub.add_parser("verify")
    asub.add_parser("tail")

    sub.add_parser("models", help="providers, keys present, quota left")
    sub.add_parser("usage", help="token usage")

    observe = sub.add_parser("observe", help="the event stream")
    observe.add_argument("--limit", type=int, default=40)
    observe.add_argument("--kind", default=None)

    serve = sub.add_parser("serve", help="observation page and JSON endpoints")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8787)
    serve.add_argument("--refresh", type=int, default=10)

    chat = sub.add_parser("chat", help="one message in, one reply out")
    chat.add_argument("text")

    start = sub.add_parser("start", help="scheduler plus the Telegram long-polling loop")
    start.add_argument("--channel", default="telegram")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    agent = AraxAgent(home=args.home)

    if args.cmd == "status":
        _out(agent.status())
    elif args.cmd == "doctor":
        providers = agent.router.status()
        keys = [p["env_key"] for p in providers if not p["key_set"]]
        _out({
            "home": agent.home,
            "writable": os.access(agent.home, os.W_OK),
            "keys_missing": keys,
            "telegram_token": bool(os.environ.get("ARAX_TELEGRAM_TOKEN")),
            "audit_ok": agent.audit.verify()[0],
            "shell_enabled": agent.allow_shell,
            "spend_limit": agent.gates.spend_limit,
        })
    elif args.cmd == "task":
        if args.tcmd == "add":
            due = None
            if args.due_in_hours:
                import time
                due = time.time() + args.due_in_hours * 3600
            twins = agent.ledger.similar(args.title)
            task = agent.ledger.add(args.title, due=due)
            agent.events.append("task.filed", task=task.id, title=args.title)
            _out({"filed": task.id, "similar_open_tasks": [t.summary() for t in twins]})
        elif args.tcmd == "list":
            _out([t.summary() for t in agent.ledger.open_tasks()])
        elif args.tcmd == "note":
            task = agent.ledger.note(args.task_id, args.text)
            _out({"task": task.id, "notes": len(task.notes)})
        elif args.tcmd == "done":
            task = agent.ledger.set_status(args.task_id, "done", close_evidence=args.evidence)
            agent.events.append("task.done", task=task.id, evidence=args.evidence)
            _out(task.summary())
    elif args.cmd == "sched":
        if args.scmd == "every":
            _out(agent.scheduler.every(args.name, args.seconds, args.action).to_dict())
        elif args.scmd == "list":
            _out(agent.scheduler.list_all())
        elif args.scmd == "tick":
            _out(agent.run_due_jobs())
    elif args.cmd == "ask":
        _out(agent.ask(args.action, detail=_kv(args.detail), amount=args.amount))
    elif args.cmd == "approve":
        _out(agent.decide(args.request_id, True))
    elif args.cmd == "deny":
        _out(agent.decide(args.request_id, False))
    elif args.cmd == "remember":
        _out(agent.memory.remember(args.text, category=args.category))
    elif args.cmd == "recall":
        _out([{"text": f["text"], "category": f.get("category", "")}
              for f in agent.memory.recall(args.query, limit=args.limit)])
    elif args.cmd == "audit":
        if args.acmd == "verify":
            ok, bad = agent.audit.verify()
            _out({"ok": ok, "first_bad_seq": bad, **agent.audit.stats()})
        else:
            _out([e.to_dict() for e in agent.audit.tail(20)])
    elif args.cmd == "models":
        _out({"providers": agent.router.status(), "keys": agent.router.key_status(),
              "quota": agent.router.quota.snapshot(),
              "fallback_allowed": agent.router.allow_fallback})
    elif args.cmd == "usage":
        print(agent.usage.report())
    elif args.cmd == "observe":
        _out(agent.observe(args.limit, kind=args.kind))
    elif args.cmd == "serve":
        from .web import serve
        print(f"arax observation page: http://{args.host}:{args.port}/  (ctrl-c to stop)")
        try:
            serve(agent, host=args.host, port=args.port, refresh=args.refresh)
        except KeyboardInterrupt:
            return 0
    elif args.cmd == "chat":
        print(agent.handle_message(0, args.text))
    elif args.cmd == "start":
        smoke = agent.smoke()
        if not smoke["ok"]:
            _out({"smoke": smoke, "note": "not claiming the bot works until these pass"})
        agent.serve_forever(channel=args.channel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
