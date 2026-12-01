#!/usr/bin/env bash
# One or more nights of panto sleep, each step in its own systemd user unit behind the GPU lock.
# The train step runs with InaccessiblePaths on every test set file of the task: it cannot read them.
# Usage: scripts/night.sh TASK_DIR NIGHTS [extra panto sleep options for every step]
#   e.g. scripts/night.sh ../models/nostos/v2q10 3 --practice new_tools.jsonl --replay old_tools.jsonl --sets main,bfcl
set -u
ENG="$(cd "$(dirname "$0")/.." && pwd)"
TASK="$(cd "$1" && pwd)"
NIGHTS="$2"
shift 2
PY="${PANTO_PY:-$ENG/../../.venv/bin/python}"
LOCK="$HOME/.cache/laertes-gpu.lock"
mapfile -t BLOCK < <("$PY" - "$TASK" <<'PY'
import json, os, sys
t = json.load(open(os.path.join(sys.argv[1], "task.json")))
d = os.path.join(sys.argv[1], t.get("data", "data"))
files = list(t["test_sets"].values()) + list((t.get("sealed_sets") or {}).values())
for f in files:                      # one unit option per line, quoted: the project path holds a space
    print(f'--property=InaccessiblePaths="{os.path.join(d, f)}"')
PY
)
step() {   # step NAME [unit options]
  local s=$1
  shift
  systemd-run --user --wait --pipe -q --unit "panto-sleep-$s-$(date +%s)" -p MemoryMax=12G -p MemorySwapMax=2G \
    --working-directory="$ENG" "$@" \
    flock "$LOCK" "$PY" -m panto.cli sleep "$TASK" --step "$s" $EXTRA
}
EXTRA="$*"
for i in $(seq 1 "$NIGHTS"); do
  echo "== night $i of $NIGHTS $(date +%H:%M)"
  step prepare || exit 1
  step train "${BLOCK[@]}" || exit 1
  step morning || exit 1
done
"$PY" -m panto.cli sleep "$TASK" --step status
