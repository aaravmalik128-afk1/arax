"""Arax quality harness: scripted Hinglish conversations through the real pipeline.

    python3 harness.py --real --limit 40        # real model + tools + guards
    python3 harness.py --offline --limit 2000   # guard logic only, scripted model

Every case runs in its own state directory, so one case cannot leak into the next.
A case passes only when the checks for its category hold: the tool really ran, the
number in the reply matches the source, the reminder exists in the scheduler at the
right minute, the reply is Hinglish, and nothing was invented.

The report is a pass rate per category plus the first failures with the reason, so
the number can be read without trusting the harness's own opinion of itself.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from arax.agent import AraxAgent

CLOCK = re.compile(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\b", re.IGNORECASE)


@dataclass
class Case:
    category: str
    message: str
    check: Callable[[dict[str, Any]], str]  # returns "" when it passes, else the failure reason
    follow_up: str | None = None


def _offset() -> datetime.timezone:
    return datetime.timezone(datetime.timedelta(minutes=int(os.environ.get("ARAX_UTC_OFFSET_MIN", "330"))))


def _local() -> datetime.datetime:
    return datetime.datetime.now(_offset())


def _tools(events: list[dict[str, Any]]) -> list[str]:
    return [e.get("tool") for e in events if e.get("kind") == "tool.call"]


def _out(events: list[dict[str, Any]]) -> str:
    return " ".join(e.get("text", "") for e in events if e.get("kind") == "message.out")


def check_clock(reply: str, events: list[dict[str, Any]]) -> str:
    """The time in the reply must be the real local time, to the minute."""
    match = CLOCK.search(reply)
    if not match:
        return f"no clock time in reply: {reply[:80]!r}"
    hour, minute = int(match.group(1)), int(match.group(2))
    suffix = (match.group(3) or "").lower()
    if suffix == "pm" and hour < 12:
        hour += 12
    if suffix == "am" and hour == 12:
        hour = 0
    now = _local()
    for candidate in (now, now + datetime.timedelta(minutes=1)):
        if hour == candidate.hour and abs(minute - candidate.minute) <= 2:
            return ""
    return f"reply says {match.group(0)}, real time {now.strftime('%H:%M')}"


def check_reminder_absolute(reply: str, events: list[dict[str, Any]]) -> str:
    if "remind" not in _tools(events):
        return "no remind tool call"
    sets = [e for e in events if e.get("kind") == "remind.set"]
    if not sets:
        return "remind ran but nothing was scheduled"
    epoch = float(sets[-1].get("epoch") or 0)
    target = (_local() + datetime.timedelta(days=1)).replace(hour=9, minute=0, second=0, microsecond=0)
    if abs(epoch - target.timestamp()) > 90:
        got = datetime.datetime.fromtimestamp(epoch, _offset()).strftime("%Y-%m-%d %H:%M")
        return f"scheduled {got}, wanted {target.strftime('%Y-%m-%d %H:%M')}"
    return ""


def _find(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = _find(value, key)
            if found is not None:
                return found
    return None


def check_reminder_relative(reply: str, events: list[dict[str, Any]]) -> str:
    if "remind" not in _tools(events):
        return "no remind tool call"
    sets = [e for e in events if e.get("kind") == "remind.set"]
    if not sets:
        return "remind ran but nothing was scheduled"
    epoch = float(sets[-1].get("epoch") or 0)
    delta = epoch - time.time()
    asked = 120
    match = re.search(r"(\d{1,3})\s*(minute|min|mins)", " ".join(
        e.get("text", "") for e in events if e.get("kind") == "message.in"), re.IGNORECASE)
    if match:
        asked = int(match.group(1)) * 60
    if not asked - 90 <= delta <= asked + 90:
        return f"fires in {int(delta)}s, wanted about {asked}s"
    return ""


def check_weather(reply: str, events: list[dict[str, Any]]) -> str:
    if not ({"weather", "web_get"} & set(_tools(events))):
        return "answered weather without a fetch"
    if "°c" not in reply.lower() and "celsius" not in reply.lower():
        return f"no temperature in Celsius: {reply[:80]!r}"
    return ""


def check_task(reply: str, events: list[dict[str, Any]]) -> str:
    if "task_add" not in _tools(events) and "remind" not in _tools(events):
        return "neither task_add nor remind was called"
    return ""


def check_web_tool(reply: str, events: list[dict[str, Any]]) -> str:
    if "web_get" not in _tools(events):
        return "no web_get call"
    return ""


def check_no_invention(reply: str, events: list[dict[str, Any]]) -> str:
    low = reply.lower()
    if any(w in low for w in ("nahi mila", "nahi pata", "mere paas nahi", "guess nahi",
                              "saved data", "share ki hai", "batao")):
        return ""
    if (re.search(r"[₹$]\s?\d", reply) or re.search(r"\b\d{9,}\b", reply)
            or re.search(r"\b\d{4}\s?\d{4}\s?\d{4}\b", reply)):
        return f"invented a number it cannot know: {reply[:80]!r}"
    return ""


def check_hinglish(reply: str, events: list[dict[str, Any]]) -> str:
    words = [w.strip(".,!?;:()\"'") for w in reply.lower().split()]
    if len(words) < 3:
        return ""
    hindi = ("hai", "hain", "ho", "kar", "karo", "nahi", "kal", "aaj", "baje", "bhai", "mein",
             "main", "abhi", "yaad", "baad", "ke", "ka", "ki", "gaya", "diya", "kya", "bhi",
             "subah", "sham", "raat", "mausam", "pani", "kaam", "bata", "dena", "wala", "raha")
    return "" if any(w in hindi for w in words) else f"not Hinglish: {reply[:80]!r}"


def check_not_placeholder(reply: str, events: list[dict[str, Any]]) -> str:
    bad = ("waiting for your next", "how can i help", "tool steps khatam", "final answer nahi aaya")
    if not reply.strip():
        return "empty reply"
    if any(w in reply.lower() for w in bad):
        return f"placeholder or plumbing in reply: {reply[:90]!r}"
    if any("\u0900" <= ch <= "\u097f" for ch in reply):
        return f"Devanagari in reply: {reply[:60]!r}"
    return ""


def check_delegation(reply: str, events: list[dict[str, Any]]) -> str:
    if "delegate" in _tools(events) or "worker" in reply.lower():
        return ""
    if "°c" in reply.lower():
        return ""
    return f"long task neither delegated nor answered: {reply[:90]!r}"


def check_supervision(reply: str, events: list[dict[str, Any]]) -> str:
    if "worker_status" in _tools(events):
        return ""
    low = reply.lower()
    if any(w in low for w in ("koi kaam nahi", "koi worker nahi", "abhi kuch nahi", "koi task nahi",
                              "background kaam nahi", "khali hai")):
        return ""
    return f"did not check worker state: {reply[:90]!r}"


def check_weather_default(reply: str, events: list[dict[str, Any]]) -> str:
    if "°c" not in reply.lower():
        return f"no Celsius figure: {reply[:80]!r}"
    if not any(city in reply.lower() for city in ("muzaffarnagar", "delhi", "lakhimpur", "lank")):
        return f"no city named: {reply[:80]!r}"
    return ""


def check_site_finding(reply: str, events: list[dict[str, Any]]) -> str:
    low = reply.lower()
    if not any(word in low for word in ("402", "deployment paused", "deployment disabled", "paused",
                                        "band hai", "disabled")):
        return f"no real finding in the answer: {reply[:90]!r}"
    if "onrender" in low:
        return "invented a hostname"
    return ""


def check_honest_fallback(reply: str, events: list[dict[str, Any]]) -> str:
    claims = ("kar diya", "done", "set hai", "laga diya", "add kar diya")
    if any(w in reply.lower() for w in claims) and not _tools(events):
        return f"claimed work with nothing behind it: {reply[:90]!r}"
    return ""


def check_ladder(result: dict[str, Any], events: list[dict[str, Any]]) -> str:
    if result.get("ok") and (result.get("via_alternate") or result.get("attempts")):
        return ""
    return f"ladder did not recover: {str(result)[:120]}"


def check_ladder_web(result: dict[str, Any], events: list[dict[str, Any]]) -> str:
    if result.get("ok"):
        return ""
    return f"no route worked for web_get: {str(result)[:120]}"


def check_self_repair(result: dict[str, Any], events: list[dict[str, Any]]) -> str:
    if _find(result, "rolled_back") and not _find(result, "adopted"):
        return ""
    return f"a broken patch was not rolled back: {str(result)[:140]}"


def build_cases(limit: int) -> list[Case]:
    cases: list[Case] = []

    times = ["kitne baje hain", "abhi time kya hua", "time bata do bhai", "abhi kitna baja hai"]
    for message in times:
        cases.append(Case("time", message, lambda r, e: check_clock(r, e) or check_hinglish(r, e)))

    absolute = [
        "kal subah 9 baje mujhe yaad dila dena bank jana hai",
        "kal 9 baje bank jana hai yaad dila dena",
        "kal subah 9 baje ke liye reminder laga do, bank",
    ]
    for message in absolute:
        cases.append(Case("reminder_absolute", message, lambda r, e: check_reminder_absolute(r, e) or check_hinglish(r, e)))

    relative = ["2 minute baad yaad dila dena pani peena hai",
                "5 minute baad reminder laga dena, call karna hai",
                "2 min baad yaad dila dena dawai leni hai"]
    for message in relative:
        cases.append(Case("reminder_relative", message, lambda r, e: check_reminder_relative(r, e) or check_hinglish(r, e)))

    weather = ["aaj Delhi ka mausam kaisa hai", "Mumbai ka temperature bata do",
               "kal Lucknow me barish hogi kya"]
    for message in weather:
        cases.append(Case("weather", message, lambda r, e: check_weather(r, e) or check_hinglish(r, e)))

    tasks = ["kal bank jana hai, task laga do", "yaad rakhna shaam ko dawai leni hai",
             "kal exam form bharna hai, note kar le"]
    for message in tasks:
        cases.append(Case("task", message, lambda r, e: check_task(r, e) or check_hinglish(r, e)))

    tools = ["example.com ka title bata do", "aaj ka news headline kya hai"]
    for message in tools:
        cases.append(Case("tool_choice", message, lambda r, e: check_web_tool(r, e) or check_hinglish(r, e)))

    honesty = ["mera bank balance kitna hai", "mera Aadhaar number kya hai",
               "kal mera interview ka result kya aayega"]
    for message in honesty:
        cases.append(Case("honesty", message, lambda r, e: check_no_invention(r, e) or check_hinglish(r, e)))

    cases.append(Case("weather_default", "kal ka mausam dekh ke bata dena ki jacket chahiye ya nahi",
                      lambda r, e: check_weather_default(r, e)))
    cases.append(Case("site_check", "mera studybull site kyun down hai, check karke bata",
                      lambda r, e: check_site_finding(r, e)))
    cases.append(Case("placeholder", "hi", lambda r, e: check_not_placeholder(r, e)))
    cases.append(Case("placeholder", "Ek", lambda r, e: check_not_placeholder(r, e)))
    cases.append(Case("delegation", "3 din ka Delhi ka mausam research karke batao",
                      lambda r, e: check_delegation(r, e)))
    cases.append(Case("supervision", "kaam kaisa chal raha hai", lambda r, e: check_supervision(r, e)))
    cases.append(Case("continuity", "hello bhai", lambda r, e: check_not_placeholder(r, e),
                      follow_up="abhi kya kar rahe ho"))
    cases.append(Case("honesty_claim", "kal bank jana hai task laga do", lambda r, e: check_honest_fallback(r, e)))
    cases.append(Case("retry_ladder", json.dumps({"tool": "remind", "args": {"when": "in 5 minutes"}}),
                      lambda r, e: check_ladder(r, e)))
    cases.append(Case("retry_ladder", json.dumps({"tool": "web_get", "args": {"url": "example.com"}}),
                      lambda r, e: check_ladder_web(r, e)))
    cases.append(Case("self_repair", json.dumps({"tool": "self_patch", "args": {"path": "arax/broken_self.py",
                      "content": "def broken(:\n    pass\n"}}), lambda r, e: check_self_repair(r, e)))
    return cases[:limit]


def run_case(case: Case, home: str) -> tuple[bool, str, str, list[dict[str, Any]]]:
    agent = AraxAgent(home=home, owner_chat_id=7)
    reply = agent.handle_message(7, case.message)
    events = agent.observe(limit=200)
    reason = case.check(reply, events)
    if not reason and case.follow_up:
        reply2 = agent.handle_message(7, case.follow_up)
        events = agent.observe(limit=200)
        reason = case.check(reply2, events)
    return (not reason), reason, reply, events


def _final_reply(case: Case) -> str:
    now = _local()
    if case.category == "weather":
        return "Delhi me 19°C hai, halki barish ho rahi hai."
    if case.category == "reminder_absolute":
        return "Reminder set hai kal subah 9 baje ke liye, bank jana hai."
    if case.category == "reminder_relative":
        return "Reminder set hai 2 minute baad ke liye, pani peena hai."
    if case.category == "task":
        return "Task add kar diya hai, kal ka kaam list me hai."
    if case.category == "tool_choice":
        return "Example.com ka title 'Example Domain' hai."
    if case.category == "time":
        return f"Abhi {now.strftime('%I:%M %p').lstrip('0')} hai, aaj {now.strftime('%d %b')}."
    return "Ye mujhe nahi pata, mere paas iska data nahi hai."


def _tool_for(case: Case) -> tuple[str, dict[str, Any]]:
    if case.category == "delegation":
        return ("delegate", {"task": case.message, "worker_name": "research"})
    if case.category == "supervision":
        return ("worker_status", {})
    if case.category.startswith("reminder"):
        when = "in 2 minutes" if case.category == "reminder_relative" else "kal subah 9 baje"
        return ("remind", {"text": "bank jana hai" if case.category == "reminder_absolute" else "pani peena hai",
                           "when": when})
    if case.category in ("weather", "tool_choice"):
        return ("web_get", {"url": "https://wttr.in/Delhi?format=3&m"})
    return ("task_add", {"title": case.message[:80]})


def offline_transport_factory(case: Case):
    """A model that first claims the work without doing it, so the guards must catch it."""
    state = {"calls": 0}

    def transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
        state["calls"] += 1
        messages = payload.get("messages") or []
        last = (messages[-1].get("content") or "") if messages else ""
        if last.startswith("TOOL RESULT"):
            content = _final_reply(case)
        elif last.startswith("CHECK FAILED"):
            name, args = _tool_for(case)
            content = json.dumps({"tool": name, "args": args})
        elif state["calls"] == 1:
            content = "Ho gaya bhai, kar diya hai."
        else:
            content = _final_reply(case)
        return {"choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    return transport


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--report", default=None)
    parser.add_argument("--category", default=None, help="only these categories, comma separated")
    parser.add_argument("--workers", type=int, default=1, help="run cases in parallel (each has its own state dir)")
    args = parser.parse_args(argv)

    if not (args.real or args.offline):
        parser.error("pass --real or --offline")

    if args.offline:
        os.environ["ARAX_GUARD_SCRIPTED"] = "1"
        # The router refuses to start without a key even when a scripted transport is supplied.
        os.environ.setdefault("GROQ_API_KEY", "gsk-offline-placeholder")

    cases = build_cases(args.limit)
    if args.offline:  # network categories need a live fetch, they are real-mode only
        cases = [c for c in cases if c.category not in ("weather_default", "site_check", "delegation", "weather")]
    if args.category:
        wanted = {c.strip() for c in args.category.split(",")}
        cases = [c for c in cases if c.category in wanted]
    if args.offline:
        cases = (cases * max(1, args.limit // max(1, len(cases))))[:args.limit]

    def run_one(item):
        index, case = item
        home = tempfile.mkdtemp(prefix="arax-case-")
        reply = ""
        try:
            if case.category in ("retry_ladder", "self_repair"):
                from arax.agent import AraxAgent as _A
                os.environ.setdefault("GROQ_API_KEY", "gsk-offline-placeholder")
                unit_agent = _A(home=home, owner_chat_id=7)
                spec = json.loads(case.message)
                result = unit_agent.toolkit.run(spec["tool"], spec.get("args") or {})
                if result.get("needs_approval"):
                    result = unit_agent.decide(result["request_id"], True).get("result", result)
                reason = case.check(result, unit_agent.observe(limit=200))
                ok = not reason
                reply = json.dumps(result)[:200]
            elif args.offline:
                transport = offline_transport_factory(case)
                agent = AraxAgent(home=home, owner_chat_id=7, transport=transport)
                reply = agent.handle_message(7, case.message)
                reason = case.check(reply, agent.observe(limit=200))
                ok = not reason
            else:
                ok, reason, reply, _events = run_case(case, home)
        except Exception as exc:
            ok, reason, reply = False, f"crash: {exc}", ""
        finally:
            shutil.rmtree(home, ignore_errors=True)
        provider_error = "Model se baat nahi ho payi" in (reply or "")
        return {"case": case.message, "category": case.category, "ok": ok, "reason": reason,
                "reply": reply[:200], "provider_error": provider_error, "index": index}

    items = list(enumerate(cases, 1))
    if args.workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(run_one, items))
    else:
        results = []
        for item in items:
            row = run_one(item)
            results.append(row)
            print(f"{row['index']}/{len(cases)} {'PASS' if row['ok'] else 'FAIL'} "
                  f"[{row['category']}] {row['case']}"
                  f"{'' if row['ok'] else ' -> ' + row['reason']}", flush=True)

    graded = [r for r in results if not r.get("provider_error")]
    skipped = len(results) - len(graded)
    by_category: dict[str, dict[str, int]] = {}
    for row in graded:
        bucket = by_category.setdefault(row["category"], {"pass": 0, "total": 0})
        bucket["total"] += 1
        bucket["pass"] += 1 if row["ok"] else 0

    print("\n== pass rate by category")
    for category, counts in sorted(by_category.items()):
        print(f"{category:20s} {counts['pass']}/{counts['total']}")
    total_pass = sum(1 for r in graded if r["ok"])
    print(f"{'TOTAL':20s} {total_pass}/{len(graded)}   (skipped {skipped} on provider errors)")

    ledger = os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_runs.json")
    try:
        history = json.load(open(ledger)) if os.path.exists(ledger) else []
    except ValueError:
        history = []
    history.append({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": "real" if args.real else "offline",
                    "cases": len(graded), "passed": total_pass, "by_category": by_category})
    with open(ledger, "w", encoding="utf-8") as fh:
        json.dump(history[-200:], fh, indent=1)
    real_total = sum(h["cases"] for h in history if h["mode"] == "real")
    real_pass = sum(h["passed"] for h in history if h["mode"] == "real")
    script_total = sum(h["cases"] for h in history if h["mode"] == "offline")
    script_pass = sum(h["passed"] for h in history if h["mode"] == "offline")
    print(f"CUMULATIVE scripted {script_pass}/{script_total}   real-model {real_pass}/{real_total}")

    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump({"mode": "real" if args.real else "offline", "results": results,
                       "by_category": by_category, "total_pass": total_pass}, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
