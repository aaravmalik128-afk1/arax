"""Run real prompts through the whole pipeline and print the replies verbatim.

This is the end-to-end watch: a real model, the real tools, the real guards, no Telegram.
Run it on a machine with normal network (the Actions runner) so a site check is not
mistaken for a bot failure:

    python3 probe.py
"""

from __future__ import annotations

import os
import tempfile
import time

from arax.agent import AraxAgent

PROMPTS = [
    "mera studybull site kyun down hai, check karke bata",
    "kal ka mausam dekh ke bata dena ki jacket chahiye ya nahi",
]


def main() -> int:
    agent = AraxAgent(home=tempfile.mkdtemp(prefix="arax-probe-"), owner_chat_id=7)
    print("SMOKE:", agent.smoke(), flush=True)
    only = (os.environ.get("PROBE_ONLY") or "").strip().lower()
    prompts = [p for p in PROMPTS if not only or only in p.lower()]
    for prompt in prompts:
        print("USER:", prompt, flush=True)
        reply = agent.handle_message(7, prompt)
        print("ARAX:", reply, flush=True)
        for _ in range(45):
            workers = agent.workers.list()
            if workers and all(w.status in ("done", "failed") for w in workers):
                break
            time.sleep(2)
        for worker in agent.workers.list():
            print(f"WORKER {worker.name} [{worker.status}] {worker.progress()}", flush=True)
            for step in worker.steps:
                print(f"  step {step.get('status')}: {step.get('title')} -> {step.get('note', '')[:200]}",
                      flush=True)
            print("  result:", (worker.result or worker.error or "")[:600], flush=True)
        for event in agent.observe(limit=40):
            if event.get("kind") in ("site.prefetch", "weather.prefetch", "claim.retry", "tool.call",
                                     "tool.error", "weather.error", "message.out"):
                detail = (event.get("result") or event.get("reason") or event.get("tool")
                          or event.get("error") or event.get("text") or "")
                print(f"  EVENT {event.get('kind')}: {str(detail)[:260]}", flush=True)
        print("-" * 70, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
