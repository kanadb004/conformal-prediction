#!/usr/bin/env bash
# Ship the current commit's tree (and .env, if present) to a session, then
# install the base package. No git clone on the VM: code travels by upload
# only (colab-usage-policy.md section 2).
# Usage: ship.sh <session-name> [pip-extras]   e.g. ship.sh pilot colab
set -euo pipefail

SESSION="${1:?usage: ship.sh <session-name> [pip-extras]}"
EXTRAS="${2:-}"

REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
cd "$REPO_ROOT"
COMMIT_SHA="$(git rev-parse HEAD)"

SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT

git archive --format=tar.gz -o "$SCRATCH/tfmcp.tgz" HEAD
colab --auth oauth2 upload -s "$SESSION" "$SCRATCH/tfmcp.tgz" /content/tfmcp.tgz

if [[ -f .env ]]; then
  colab --auth oauth2 upload -s "$SESSION" .env /content/.env
fi

PIP_TARGET="/content/tfmcp"
if [[ -n "$EXTRAS" ]]; then
  PIP_TARGET="/content/tfmcp[$EXTRAS]"
fi

cat > "$SCRATCH/setup.py" <<PYEOF
import subprocess
subprocess.run(
    "mkdir -p /content/tfmcp && tar -xzf /content/tfmcp.tgz -C /content/tfmcp "
    "&& pip install -q -e '$PIP_TARGET'",
    shell=True, check=True,
)
print("shipped commit $COMMIT_SHA")
PYEOF
colab --auth oauth2 exec -s "$SESSION" -f "$SCRATCH/setup.py" --timeout 600

echo "ship: shipped commit $COMMIT_SHA to session $SESSION (extras=${EXTRAS:-none})"
