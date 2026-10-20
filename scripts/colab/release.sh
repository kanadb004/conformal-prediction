#!/usr/bin/env bash
# Stop the session (R5), confirm it is gone, and append the required
# reproducibility line to docs/colab-sessions.log.
# Usage: release.sh <session> <hardware> <commit> <chunk-ids> <start-time-utc> <usage-before> <outcome>
set -euo pipefail

SESSION="${1:?}"
HARDWARE="${2:?}"
COMMIT="${3:?}"
CHUNKS="${4:?}"
START="${5:?}"
USAGE_BEFORE="${6:?}"
OUTCOME="${7:?}"

colab --auth oauth2 stop -s "$SESSION" || true

SESSIONS_OUT="$(colab --auth oauth2 sessions 2>&1)"
echo "$SESSIONS_OUT"
if echo "$SESSIONS_OUT" | grep -q "$SESSION"; then
  echo "release: '$SESSION' is still listed after stop (R5) - check manually" >&2
  exit 1
fi

USAGE_AFTER="$(colab --auth oauth2 usage 2>&1 | grep -i balance || echo 'unknown')"
END="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
LOG="$REPO_ROOT/docs/colab-sessions.log"
printf '%s | %s | %s | %s | %s | %s-%s | %s | %s | %s\n' \
  "$(date -u +%Y-%m-%d)" "$SESSION" "$HARDWARE" "$COMMIT" "$CHUNKS" "$START" "$END" \
  "$USAGE_BEFORE" "$USAGE_AFTER" "$OUTCOME" >> "$LOG"

echo "release: stopped $SESSION; logged to $LOG"
