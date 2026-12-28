#!/usr/bin/env bash
# Encrypt / decrypt the Arax state directory.
#
# The hosted bot keeps its state on a public branch so the free runner can pick it up
# again. Plaintext there would publish the owner's messages and remembered facts, so
# the branch only ever holds one encrypted blob: .arax.enc.
#
#   STATE_KEY=... scripts/state.sh encrypt state.tar .arax.enc
#   STATE_KEY=... scripts/state.sh decrypt .arax.enc state.tar
#   scripts/state.sh keygen
set -euo pipefail

mode="${1:-}"
case "$mode" in
  keygen)
    # 32 random bytes, base64. Print once, put it in the repo secret, keep no copy in git.
    openssl rand -base64 32
    ;;
  encrypt|decrypt)
    in="${2:?usage: state.sh encrypt|decrypt <in> <out>}"
    out="${3:?usage: state.sh encrypt|decrypt <in> <out>}"
    if [ -z "${STATE_KEY:-}" ]; then
      echo "state.sh: STATE_KEY is not set" >&2
      exit 2
    fi
    flag=""
    [ "$mode" = "decrypt" ] && flag="-d"
    openssl enc $flag -aes-256-cbc -pbkdf2 -iter 200000 -salt \
      -in "$in" -out "$out" -pass env:STATE_KEY
    ;;
  *)
    echo "usage: state.sh keygen | encrypt <in> <out> | decrypt <in> <out>" >&2
    exit 2
    ;;
esac
