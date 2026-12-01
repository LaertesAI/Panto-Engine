#!/usr/bin/env bash
# Runs panto goal without a human: one step after the other, in the day only. Started by laertes-goal.service.
# Waits while ~/.cache/laertes/night.mode exists (the night belongs to the sleep cycle), while a nostos-* round unit
# is queued or running (rounds started by hand go first) and while day dreams run. Each step runs in its own unit
# behind the GPU lock. Train cannot read the test sets; no step but "final" can read the sealed sets.
# A step pauses at 23:00 by itself (PANTO_STOP_FILE is the night mode file) and continues the next day.
# Settings: ~/.config/laertes/goal.env with TASK=/path/to/task. Without the file the runner exits.
set -u
ENG="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PANTO_PY:-$ENG/../../.venv/bin/python}"
CONF="${GOAL_CONF:-$HOME/.config/laertes/goal.env}"
C="$HOME/.cache/laertes"
NIGHT="$C/night.mode"
LOCK="$HOME/.cache/laertes-gpu.lock"
mkdir -p "$C"
cd "$ENG" || exit 1                  # python -m panto.cli needs the engine folder (the service starts in $HOME)
mem_ok() {   # RAM available >= 6 GiB and swap used < 12 GiB (systemd-oomd killed the desktop at 31.6 of 33.5 GB, 01.12.)
  awk '/MemAvailable/ {a = $2} /SwapTotal/ {t = $2} /SwapFree/ {f = $2} END {exit !(a >= 6 * 1048576 && t - f < 12 * 1048576)}' /proc/meminfo
}
say() { echo "$(date '+%F %T') $*"; }
test -f "$CONF" || { say "no $CONF, nothing to do"; exit 0; }
# shellcheck disable=SC1090
source "$CONF"
blocks() {   # blocks tests|sealed -> InaccessiblePaths options
  "$PY" - "$TASK" "$1" <<'PY'
import json, os, sys
t = json.load(open(os.path.join(sys.argv[1], "task.json")))
d = os.path.join(sys.argv[1], t.get("data", "data"))
files = list((t.get("sealed_sets") or {}).values())
if sys.argv[2] == "tests":
    files += list(t["test_sets"].values())
for f in files:                      # one unit option per line, quoted: the project path holds a space
    print(f'--property=InaccessiblePaths="{os.path.join(d, f)}"')
PY
}
mapfile -t B_TRAIN < <(blocks tests)
mapfile -t B_OTHER < <(blocks sealed)
fails=0
last=""
say "goal runner start, task $TASK"
while true; do
  if [ -e "$NIGHT" ]; then sleep 60; continue; fi
  if systemctl --user list-units --state=active --no-legend 'nostos-*' | grep -q . \
     || systemctl --user is-active -q panto-dream; then
    sleep 300
    continue
  fi
  mem_ok || { sleep 120; continue; }
  [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2300 ] || { sleep 120; continue; }
  n="" s=""
  read -r n s < <("$PY" -m panto.cli goal "$TASK" --step pending 2>>"$C/goal.err" | grep -E '^[0-9]+ [a-z_]+$')
  [ -n "$s" ] || { say "pending gave no step, see $C/goal.err"; sleep 600; continue; }
  case "$s" in
    done) say "goal reached and checked, runner ends"; exit 0 ;;
    wait) sleep 600; continue ;;
    train) extra=("${B_TRAIN[@]}") ;;
    final) extra=() ;;
    *) extra=("${B_OTHER[@]}") ;;
  esac
  say "round $n $s"
  # shellcheck disable=SC2086
  # MemoryMax: a step that grows past 12 GB dies alone; steps are resumable, the desktop is not.
  systemd-run --user --wait --pipe -q --unit "laertes-goal-step-$s-$(date +%s)" -p MemoryMax=12G -p MemorySwapMax=2G \
    -p TimeoutStopSec=900 --setenv=PANTO_STOP_FILE="$NIGHT" --working-directory="$ENG" "${extra[@]}" \
    bash -c 'exec 9>"$0"; flock 9; exec "$@"' "$LOCK" "$PY" -m panto.cli goal "$TASK" --step "$s"
  rc=$?
  if [ $rc -eq 0 ] || [ $rc -eq 75 ]; then
    fails=0
    continue
  fi
  [ "$last" = "$n $s" ] && fails=$((fails + 1)) || fails=1
  last="$n $s"
  say "round $n $s failed with $rc ($fails in a row)"
  if [ $fails -ge 3 ]; then
    say "three failures of the same step, waiting 6 hours"
    sleep 21600
  else
    sleep 300
  fi
done
