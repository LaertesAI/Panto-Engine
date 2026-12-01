"""Pause for panto sleep in idle mode, on Linux, macOS and Windows.

Two ways to ask for a pause: a signal (SIGTERM, SIGUSR1 where it exists, SIGBREAK on Windows) or a stop file (the
path in PANTO_STOP_FILE, checked once per batch). Long steps check requested() after every batch, save what they
have, and exit with code 75. The next start of the same step continues from the saved state."""
import os
import signal
import sys

PAUSED = 75
_stop = False


def install():
    def handler(sig, frame):
        global _stop
        _stop = True
        print(f"signal {sig}: pausing after this batch", flush=True)
    for name in ("SIGTERM", "SIGUSR1", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), handler)


def requested():
    f = os.environ.get("PANTO_STOP_FILE")
    return _stop or bool(f and os.path.exists(f))


def exit_paused(what):
    print(f"paused: {what}", flush=True)
    sys.exit(PAUSED)
