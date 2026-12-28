"""Read-only checks for the hosted bot, run on the runner so the real env is exercised.

    python3 scripts/verify_guard.py      # owner filter: a stranger is refused, the owner is not

Prints only what is safe in a public run log: chat ids are the ones already in the
workflow file, and no message text or state content is printed.
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arax.agent import AraxAgent  # noqa: E402


def stub(url, payload, headers, timeout=90):
    """A transport that answers like a model, so the check never spends a request."""
    return {"choices": [{"message": {"content": "stub reply"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def main() -> int:
    owner = os.environ.get("ARAX_OWNER_CHAT_ID", "").strip()
    environ = {"NVIDIA_API_KEY": "verify-stub", "ARAX_OWNER_CHAT_ID": owner}
    agent = AraxAgent(home=tempfile.mkdtemp(prefix="arax-verify-"), environ=environ, transport=stub)

    print(f"owner_configured={agent.owner_chat_id is not None} allow_any_chat={agent.allow_any_chat}")
    guard = [e for e in agent.events.tail(50) if e["kind"] == "owner.guard"]
    print("owner.guard:", guard[-1] if guard else "missing")
    if not agent.owner_chat_id:
        print("FAIL: no owner chat configured, the bot would answer nobody")
        return 1

    foreign_chat = 999999999
    reply = agent.handle_message(foreign_chat, "hello from a stranger")
    kinds = [(e["kind"], e.get("reason", "")) for e in agent.events.tail(3)]
    print(f"stranger {foreign_chat} -> {reply!r}")
    print("events:", kinds)
    if reply != "Ye bot private hai." or not any(k == "message.refused" for k, _ in kinds):
        print("FAIL: a stranger was not refused")
        return 1

    owner_reply = agent.handle_message(int(agent.owner_chat_id), "hi")
    print(f"owner {agent.owner_chat_id} -> {owner_reply!r}")
    if owner_reply == "Ye bot private hai.":
        print("FAIL: the owner was refused too")
        return 1
    print("GUARD OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
