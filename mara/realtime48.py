"""One monotonic clock for a running local Core48. No network or polling input."""
from threading import Event, RLock, Thread
from time import monotonic_ns

from .dialogue48 import SECOND, STEP


class LiveClock:
    """Run a private core. All access goes through call() while running."""

    def __init__(self, core):
        self._core = core
        self._lock = RLock()
        self._stop = Event()
        self._failure = None
        self._thread = Thread(target=self._run, name="mara-clock", daemon=True)

    def start(self):
        with self._lock:
            if self._stop.is_set() or self._thread.ident is not None:
                raise RuntimeError("clock already used")
            self._last = monotonic_ns()
            self._thread.start()
        return self

    def _sync(self):
        now = monotonic_ns()
        self._core.advance_ns(now-self._last)
        self._last = now

    def _run(self):
        try:
            while not self._stop.wait(STEP/SECOND):
                with self._lock:
                    if not self._stop.is_set():
                        self._sync()
        except Exception as exc:
            self._failure = exc
            self._stop.set()

    def call(self, operation, *args, **kwargs):
        with self._lock:
            if self._failure:
                raise RuntimeError("clock failed") from self._failure
            if self._stop.is_set() or not self._thread.is_alive():
                raise RuntimeError("clock is not running")
            self._sync()
            return operation(self._core, *args, **kwargs)

    def close(self):
        with self._lock:
            if self._thread.is_alive() and not self._stop.is_set():
                self._stop.set()
                self._sync()
            self._stop.set()
        if self._thread.ident is not None:
            self._thread.join()
        if self._failure:
            raise RuntimeError("clock failed") from self._failure

    __enter__ = start

    def __exit__(self, *args):
        self.close()
