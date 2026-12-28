# Arax

A small personal agent that runs on your own machine. You talk to it on Telegram, it answers with a
free model API, and everything it does is written down: a task ledger, an approval gate in front of
anything risky, a hash-chained audit log, and a page you can open to see what it is doing.

Python 3.10+, standard library only. Nothing to install.

## Quick start

```bash
cp .env.example .env      # put one model key in it (NVIDIA, Groq or DeepSeek)
python3 -m arax doctor    # checks keys, state directory, audit chain
python3 -m arax status    # what Arax sees right now
python3 -m arax chat "kitne baje hain?"
```

Telegram:

```bash
# in .env: ARAX_TELEGRAM_TOKEN=<token from @BotFather>, ARAX_OWNER_CHAT_ID=<your chat id>
python3 -m arax start
```

Only `ARAX_OWNER_CHAT_ID` is answered. With no owner set the bot answers nobody and logs
`message.refused` for every message, because the alternative (answer everyone) hands your model
keys and tool surface to anyone who finds the bot. `ARAX_ALLOW_ANY_CHAT=1` opens it on purpose for
local play.

The observation page:

```bash
python3 -m arax serve     # http://127.0.0.1:8787/
```

It binds loopback only, because the stream holds your own activity.

## What works today

| Piece | Where | Notes |
| --- | --- | --- |
| Task ledger | `arax/core/ledger.py` | durable across restarts, flags near-duplicate titles |
| Schedules | `arax/core/schedules.py` | retries with backoff, then stands down; pause/resume |
| Approval gates | `arax/core/gates.py` | risky tools wait for a yes; money has a hard daily cap |
| Audit log | `arax/core/audit.py` | hash chain, `arax audit verify` re-checks it |
| Memory | `arax/core/memory.py` | facts with categories, TTL, corrections, keyword + vector recall |
| Tool registry | `arax/core/connectors.py` + `arax/tools.py` | every tool declares its fields; calls are validated and retried |
| Model router | `arax/router.py` | NVIDIA, Groq, DeepSeek from environment keys, per-provider daily quota |
| Telegram | `arax/telegram.py` | long polling, one worker per chat, typing indicator, worker watchdog |
| Self-observation | `arax/events.py`, `arax/web.py` | one JSONL event stream, `arax observe`, the HTML page |
| Tests | `tests/` | 82 tests, `python3 -m pytest` (pytest is the only dev dependency) |

## How one message is handled

```
Telegram -> handle_message -> router (which provider, quota left)
          -> model answers with {"tool": ..., "args": ...} or plain text
          -> gate (low risk runs, anything else asks)
          -> tool -> result goes back to the model
          -> reply -> events.jsonl + audit.jsonl
```

The router never quietly switches providers. If the chosen provider fails or its daily quota is used
up, the call fails and says why. Set `ARAX_ALLOW_FALLBACK=1` to allow a switch; each one is logged as
a `router.fallback` event and named on the completion.

## Hosted state

The GitHub Actions bot keeps its state on the `arax-state` branch so a fresh runner can pick it up.
That branch is public, so it holds exactly one file: `.arax.enc`, the state directory as an
`openssl enc -aes-256-cbc -pbkdf2` blob keyed by the `STATE_KEY` repo secret (`scripts/state.sh`).
No plaintext memory, events or history is ever committed. A run without `STATE_KEY` fails loudly
instead of pushing unencrypted state.

## Approvals

Anything that writes a file, runs a shell command, or spends is held:

```bash
python3 -m arax observe --kind gate      # see what is waiting
python3 -m arax approve <request_id>
python3 -m arax deny <request_id>
```

`ARAX_SPEND_LIMIT` is `0` by default, so every amount needs an explicit yes. The cap is per day.

## Tools it has now

`now`, `recall`, `remember`, `task_add`, `task_list`, `task_done`, `schedule_list`, `memory_stats`,
`audit_verify`, `web_get` (public pages, egress allowlist), `write_file` (inside the Arax workspace
only), `run_shell` (off unless `ARAX_ALLOW_SHELL=1`).

## Not done yet

- No browser tool, no voice notes, no photo input.
- Conversation history is per process: the last few turns per chat are kept in memory and reset when
  Arax restarts. Durable memory is the `memory` store, not the chat log.
- No paying tool exists, so the money path is only exercised by the gate and its tests.
- No multi-user support: one owner chat id, one state directory.

## Licence

MIT. See `LICENSE`. `NOTICE` lists the upstream code this is built on (the UNY core, MIT) and the
projects whose ideas shaped it (aakash, AGPL-3.0; auroloop platform, Polyform Shield), whose code is
not used here.
