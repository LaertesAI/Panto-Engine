#!/usr/bin/env bash
# Dreams while the PC is on and nobody uses it. hypridle calls "start" after 20 minutes without input and "stop" on
# the first input again (listener in ~/.config/hypr/hypridle.conf):
#   dream_idle.sh start   starts the loop unit panto-dream, unless it runs, the GPU lock is taken or the card is full
#   dream_idle.sh stop    the running step finishes its batch, saves and exits with 75; the loop ends after it
#   dream_idle.sh loop    (inside panto-dream) runs the pending steps of panto sleep night after night
# Settings in ~/.config/laertes/dream.env (no file: no dreams):
#   TASK=/path/to/task   TAG=dream   UNTIL=30 (last night)   OPTS="--practice ... --replay ... --sets ..."
# The train step runs in its own unit with InaccessiblePaths on every test set file of the task.
set -u
ENG="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PANTO_PY:-$ENG/../../.venv/bin/python}"
CONF="${DREAM_CONF:-$HOME/.config/laertes/dream.env}"
STOP="$HOME/.cache/laertes/dream.stop"
LOCK="$HOME/.cache/laertes-gpu.lock"
LOG="$HOME/.cache/laertes/dream.log"
mkdir -p "$HOME/.cache/laertes"

case "${1:-}" in
start)
  test -f "$CONF" || exit 0
  systemctl --user is-active -q panto-dream && exit 0
  flock -n "$LOCK" true || { echo "$(date '+%F %T') GPU lock taken, no dreams" >> "$LOG"; exit 0; }
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  [ "$free" -ge 2300 ] || { echo "$(date '+%F %T') $free MiB free, no dreams" >> "$LOG"; exit 0; }
  rm -f "$STOP"
  systemd-run --user -q --unit panto-dream -p ManagedOOMPreference=avoid --working-directory="$ENG" \
    bash -c "'$0' loop >> '$LOG' 2>&1"
  ;;
stop)
  systemctl --user is-active -q panto-dream || exit 0
  touch "$STOP"
  systemctl --user kill --kill-whom=main --signal=SIGUSR1 'panto-dream-step-*' 2>/dev/null
  exit 0
  ;;
loop)
  # shellcheck disable=SC1090
  source "$CONF"
  BLOCK=$("$PY" - "$TASK" <<'PY'
import json, os, sys
t = json.load(open(os.path.join(sys.argv[1], "task.json")))
d = os.path.join(sys.argv[1], t.get("data", "data"))
print(" ".join(f"-p InaccessiblePaths={os.path.join(d, f)}" for f in t["test_sets"].values()))
PY
)
  echo "$(date '+%F %T') dreams start, cycle $TAG"
  while [ ! -e "$STOP" ]; do
    read -r n s < <("$PY" -m panto.cli sleep "$TASK" --tag "$TAG" --step pending | grep -E '^[0-9]+ [a-z]+$')
    [ "$n" -gt "$UNTIL" ] && { echo "night $n is past $UNTIL, cycle done"; break; }
    extra=""
    [ "$s" = train ] && extra="$BLOCK"
    echo "$(date '+%F %T') night $n $s"
    # The python process holds the lock through fd 9 and is the main process of the unit, so "stop" can signal it
    # alone (--kill-whom=main) and it saves before it exits.
    # shellcheck disable=SC2086
    systemd-run --user --wait --pipe -q --unit "panto-dream-step-$s-$(date +%s)" -p ManagedOOMPreference=avoid \
      -p TimeoutStopSec=900 --setenv=PANTO_STOP_FILE="$STOP" --working-directory="$ENG" $extra bash -c 'exec 9>"$0"; flock 9; exec "$@"' \
      "$LOCK" "$PY" -m panto.cli sleep "$TASK" --tag "$TAG" --step "$s" --night "$n" $OPTS
    rc=$?
    if [ $rc -ne 0 ]; then
      [ -e "$STOP" ] && break
      echo "$(date '+%F %T') night $n $s failed with $rc"
      break
    fi
  done
  echo "$(date '+%F %T') dreams pause"
  ;;
*)
  echo "usage: $0 start|stop|loop" >&2
  exit 2
  ;;
esac
