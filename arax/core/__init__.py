"""Core modules copied from the UNY project (MIT, see NOTICE).

Each module is a self-contained, standard-library-only piece:

  ledger.py      durable task ledger
  schedules.py   background schedules with retry and stand-down
  gates.py       approval gates with a spend cap
  memory.py      durable facts with keyword and hashed-vector recall
  connectors.py  tool registry with schema validation and retries
  audit.py       hash-chained audit log
  usage.py       token usage tracking
  vault.py       encrypted local secret store + egress allowlist
"""
