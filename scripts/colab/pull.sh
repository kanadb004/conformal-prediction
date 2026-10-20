#!/usr/bin/env bash
# Pull a finished results file off the VM, so results never live only there.
# Usage: pull.sh <session-name> <remote-path> <local-path>
set -euo pipefail

SESSION="${1:?usage: pull.sh <session-name> <remote-path> <local-path>}"
REMOTE="${2:?usage: pull.sh <session-name> <remote-path> <local-path>}"
LOCAL="${3:?usage: pull.sh <session-name> <remote-path> <local-path>}"

mkdir -p "$(dirname "$LOCAL")"
colab --auth oauth2 download -s "$SESSION" "$REMOTE" "$LOCAL"
echo "pull: $REMOTE -> $LOCAL"
