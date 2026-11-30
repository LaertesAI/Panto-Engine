"""Pause for panto sleep in idle mode. SIGTERM or SIGUSR1 sets a flag. Long steps check it after every batch, save
what they have, and exit with code 75. The next start of the same step continues from the saved state."""
import signal
import sys

PAUSED = 75
_stop = False


def install():
    def handler(sig, frame):
        global _stop
        _stop = True
        print(f"signal {sig}: pausing after this batch", flush=True)
    for s in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(s, handler)


def requested():
    return _stop


def exit_paused(what):
    print(f"paused: {what}", flush=True)
    sys.exit(PAUSED)
