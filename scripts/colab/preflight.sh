#!/usr/bin/env bash
# Preflight: enforces colab-usage-policy.md R2-R4 and fails closed.
# Usage: preflight.sh [T4]   (omit the argument for a CPU runtime)
set -euo pipefail

HARDWARE="${1:-}"
if [[ -n "$HARDWARE" && "$HARDWARE" != "T4" ]]; then
  echo "preflight: refusing hardware '$HARDWARE' (R2: T4 or CPU only)" >&2
  exit 1
fi

echo "preflight: checking usage (R3)..."
USAGE_OUT="$(colab --auth oauth2 usage 2>&1)" || {
  echo "preflight: 'colab usage' failed to run; cannot verify balance (R3) - stop" >&2
  echo "$USAGE_OUT" >&2
  exit 1
}
echo "$USAGE_OUT"

if echo "$USAGE_OUT" | grep -qiE 'billing|payment|past due|upgrade|purchase'; then
  echo "preflight: usage output mentions billing/payment (R1/R7) - stop and ask the user" >&2
  exit 1
fi

BALANCE_VAL="$(echo "$USAGE_OUT" | grep -i 'balance' | grep -oE -- '-?[0-9]+\.[0-9]+' | head -1 || true)"
if [[ -z "$BALANCE_VAL" ]]; then
  echo "preflight: could not parse a numeric balance from usage output (R3) - stop" >&2
  exit 1
fi
if awk "BEGIN{exit !($BALANCE_VAL < 0)}"; then
  echo "preflight: negative balance ($BALANCE_VAL) (R7) - stop immediately and ask the user" >&2
  exit 1
fi

echo "preflight: checking active sessions (R4)..."
SESSIONS_OUT="$(colab --auth oauth2 sessions 2>&1)" || {
  echo "preflight: 'colab sessions' failed to run - stop" >&2
  echo "$SESSIONS_OUT" >&2
  exit 1
}
echo "$SESSIONS_OUT"

if ! echo "$SESSIONS_OUT" | grep -qi 'no active sessions'; then
  # Lines marked [?] are sessions the CLI did not create (R6): leave them
  # alone, they don't count against the one-CLI-session limit (R4).
  CLI_SESSIONS="$(echo "$SESSIONS_OUT" | grep -v '\[?\]' | grep -vi 'no active sessions' || true)"
  if [[ -n "$CLI_SESSIONS" ]]; then
    echo "preflight: a CLI-created session is already running (R4) - stop:" >&2
    echo "$CLI_SESSIONS" >&2
    exit 1
  fi
fi

echo "preflight: OK (hardware=${HARDWARE:-CPU}, balance=$BALANCE_VAL, no CLI session running)"
