#!/usr/bin/env bash
# Launch a job detached on the VM, so it survives a dropped local connection.
# Usage: launch.sh <session-name> <remote-command...>
#   e.g. launch.sh pilot python scripts/run_pilot.py --chunk 0
set -euo pipefail

SESSION="${1:?usage: launch.sh <session-name> <remote-command...>}"
shift
REMOTE_CMD="$*"
if [[ -z "$REMOTE_CMD" ]]; then
  echo "launch: no remote command given" >&2
  exit 1
fi

SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT

cat > "$SCRATCH/launch.py" <<PYEOF
import subprocess
subprocess.Popen(
    "cd /content/tfmcp && nohup $REMOTE_CMD > /content/job.log 2>&1 &",
    shell=True,
)
print("launched: $REMOTE_CMD")
PYEOF
colab --auth oauth2 exec -s "$SESSION" -f "$SCRATCH/launch.py"
