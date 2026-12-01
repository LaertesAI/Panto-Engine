#!/usr/bin/env bash
# Dreams of panto sleep: every night from 23:00 to 07:00, and in the day while the PC is on, idle and no round runs.
#   dream_idle.sh night   (timer 23:00) night mode on: dreams start and keep the GPU, idle input does not stop them;
#                         round units wait while ~/.cache/laertes/night.mode exists
#   dream_idle.sh day     (timer 07:00) night mode off: the running step finishes its batch, saves, exits with 75;
#                         then the morning report of the night is written
#   dream_idle.sh start   (hypridle, 20 minutes idle) dreams start in the day unless a nostos unit is queued or
#                         running, the GPU lock is taken or the card is full
#   dream_idle.sh stop    (hypridle, input again) in the day: pause as in "day"; at night: nothing
#   dream_idle.sh loop    (inside the unit panto-dream) runs the pending steps night after night
# Settings in ~/.config/laertes/dream.env (no file: no dreams):
#   TASK=/path/to/task   TAG=dream   UNTIL=365 (last night)   OPTS="--practice ... --replay ... --sets ..."
# The cycle must exist (panto sleep --step init); the loop waits for runs/<TAG>/state.json.
# The train step runs in its own unit with InaccessiblePaths on every test set file of the task.
set -u
ENG="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PANTO_PY:-$ENG/../../.venv/bin/python}"
CONF="${DREAM_CONF:-$HOME/.config/laertes/dream.env}"
C="$HOME/.cache/laertes"
STOP="$C/dream.stop"
NIGHT="$C/night.mode"
LOCK="$HOME/.cache/laertes-gpu.lock"
LOG="$C/dream.log"
mkdir -p "$C"
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }

launch() {
  systemctl --user is-active -q panto-dream && return 0
  rm -f "$STOP"
  systemd-run --user -q --unit panto-dream -p ManagedOOMPreference=avoid --working-directory="$ENG" \
    bash -c "'$0' loop >> '$LOG' 2>&1"
}

pause_steps() {
  touch "$STOP"
  systemctl --user kill --kill-whom=main --signal=SIGUSR1 'panto-dream-step-*' 2>/dev/null
}

case "${1:-}" in
night)
  test -f "$CONF" || exit 0
  touch "$NIGHT"
  say "night mode on"
  launch
  ;;
day)
  rm -f "$NIGHT"
  say "night mode off"
  if systemctl --user is-active -q panto-dream; then
    pause_steps
    for i in $(seq 1 180); do systemctl --user is-active -q panto-dream || break; sleep 5; done
  fi
  # shellcheck disable=SC1090
  test -f "$CONF" && source "$CONF" && "$PY" "$ENG/scripts/dream_report.py" "$TASK" "$TAG" >> "$LOG" 2>&1
  ;;
start)
  test -f "$CONF" || exit 0
  test -e "$NIGHT" && { launch; exit 0; }
  systemctl --user is-active -q panto-dream && exit 0
  systemctl --user is-active -q laertes-goal && { say "panto goal owns the day, no day dreams"; exit 0; }
  if systemctl --user list-units --state=active --no-legend 'nostos-*' | grep -q .; then
    say "a nostos round is queued or running, no day dreams"
    exit 0
  fi
  flock -n "$LOCK" true || { say "GPU lock taken, no day dreams"; exit 0; }
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  [ "$free" -ge 2300 ] || { say "$free MiB free, no day dreams"; exit 0; }
  say "idle, day dreams"
  launch
  ;;
stop)
  test -e "$NIGHT" && exit 0
  systemctl --user is-active -q panto-dream || exit 0
  say "input, day dreams pause"
  pause_steps
  ;;
loop)
  # shellcheck disable=SC1090
  source "$CONF"
  # One unit option per line, the path in quotes: the project path holds a space (night 1 failed on it, 01.12.2026).
  blocks() {
    "$PY" - "$TASK" "$1" <<'PY'
import json, os, sys
t = json.load(open(os.path.join(sys.argv[1], "task.json")))
d = os.path.join(sys.argv[1], t.get("data", "data"))
files = list((t.get("sealed_sets") or {}).values())
if sys.argv[2] == "tests":
    files += list(t["test_sets"].values())
for f in files:
    print(f'--property=InaccessiblePaths="{os.path.join(d, f)}"')
PY
  }
  mapfile -t BLOCK < <(blocks tests)
  mapfile -t SEALED < <(blocks sealed)
  STATE="$TASK/runs/$TAG/state.json"
  say "dreams start, cycle $TAG"
  while [ ! -e "$STOP" ] && [ ! -e "$STATE" ]; do
    say "waiting for $STATE"
    sleep 300
  done
  while [ ! -e "$STOP" ]; do
    n="" s=""
    read -r n s < <(cd "$ENG" && "$PY" -m panto.cli sleep "$TASK" --tag "$TAG" --step pending | grep -E '^[0-9]+ [a-z]+$')
    [ -n "$s" ] || { say "pending gave no step"; break; }
    [ "$n" -gt "$UNTIL" ] && { say "night $n is past $UNTIL, cycle done"; break; }
    extra=("${SEALED[@]}")
    [ "$s" = train ] && extra=("${BLOCK[@]}")
    say "night $n $s"
    # The python process holds the lock through fd 9 and is the main process of the unit, so a pause can signal it
    # alone (--kill-whom=main) and it saves before it exits.
    # shellcheck disable=SC2086
    until awk '/MemAvailable/ {a = $2} /SwapTotal/ {t = $2} /SwapFree/ {f = $2} END {exit !(a >= 6 * 1048576 && t - f < 12 * 1048576)}' /proc/meminfo \
          && [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2300 ]; do
      [ -e "$STOP" ] && break 2
      sleep 120                       # RAM guard: systemd-oomd killed the desktop at 31.6 of 33.5 GB (01.12.2026)
    done
    systemd-run --user --wait --pipe -q --unit "panto-dream-step-$s-$(date +%s)" -p MemoryMax=12G -p MemorySwapMax=2G \
      -p TimeoutStopSec=900 --setenv=PANTO_STOP_FILE="$STOP" --working-directory="$ENG" "${extra[@]}" \
      bash -c 'exec 9>"$0"; flock 9; exec "$@"' "$LOCK" "$PY" -m panto.cli sleep "$TASK" --tag "$TAG" --step "$s" \
      --night "$n" $OPTS
    rc=$?
    if [ $rc -ne 0 ]; then
      [ -e "$STOP" ] && break
      say "night $n $s failed with $rc"
      break
    fi
  done
  say "dreams pause"
  ;;
*)
  echo "usage: $0 night|day|start|stop|loop" >&2
  exit 2
  ;;
esac
