#!/usr/bin/env bash
# Tail the job log on the VM. Call this every 10-15 minutes, not tighter
# (colab-usage-policy.md section 4).
# Usage: poll.sh <session-name> [tail-bytes]
set -euo pipefail

SESSION="${1:?usage: poll.sh <session-name> [tail-bytes]}"
TAIL_BYTES="${2:-3000}"

SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT

cat > "$SCRATCH/poll.py" <<PYEOF
try:
    data = open("/content/job.log").read()
except FileNotFoundError:
    data = "(no job.log yet)"
print(data[-$TAIL_BYTES:])
PYEOF
colab --auth oauth2 exec -s "$SESSION" -f "$SCRATCH/poll.py"
