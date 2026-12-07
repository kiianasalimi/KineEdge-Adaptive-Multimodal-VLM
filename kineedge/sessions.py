"""Per-session state and its lifecycle: create, look up, idle expiry, eviction, shutdown.

Each session owns its pipeline (and so its own pose backend, detector, teach recording), a single-flight lock,
its last keyframe for an on-demand VLM check, and its timestamps. Nothing session-specific lives anywhere else.
Deliberately shared: the VLM worker (one request in flight for the whole process; results keyed by session id),
the reference store (one atomic file per reference) and read-only settings.
"""
from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from typing import Callable

from .config import event


class Session:
    def __init__(self, sid: str, pipeline, label: str, source_type: str, auto_context: bool, now: float):
        self.id, self.pipeline, self.label, self.source_type, self.auto_context = sid, pipeline, label, source_type, auto_context
        self.lock = threading.Lock()
        self.keyframe = None
        self.decision = None  # v1 teach: exercise-understanding result (incl. the image sent to Qwen), memory only
        self.auto_fired = False
        self.closed = False
        self.created = self.last_seen = now

    def close(self):
        with self.lock:  # waits for a frame in progress
            if self.closed:
                return
            self.closed, self.keyframe, self.decision = True, None, None
            try:
                self.pipeline.backend.close()
            finally:
                self.pipeline.release()

    def memory_bytes(self) -> int:
        frame = self.keyframe[0].nbytes if self.keyframe is not None else 0
        return self.pipeline.memory_bytes() + frame


class SessionManager:
    """Bounded, thread-safe table of live sessions.

    - At most `max_sessions`; creating one more closes the oldest (as before Phase 2).
    - A session not used for `idle_ttl_s` is closed on the next create or lookup.
    - `close_all` runs on server shutdown.
    Sessions are closed outside the table lock, so a slow close never blocks other sessions.
    """

    def __init__(self, max_sessions: int, idle_ttl_s: float, clock: Callable[[], float] = time.monotonic,
                 on_drop: Callable[[str], None] | None = None):
        self.max_sessions, self.idle_ttl_s, self.clock, self.on_drop = max_sessions, idle_ttl_s, clock, on_drop
        self._table: "OrderedDict[str, Session]" = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._table)

    def __contains__(self, sid: str) -> bool:
        return sid in self._table

    def _expired(self, now: float) -> list[str]:
        return [sid for sid, s in self._table.items() if now - s.last_seen > self.idle_ttl_s and not s.lock.locked()]

    def _close(self, dropped: list[tuple[Session, str]]):
        for s, reason in dropped:
            if self.on_drop:
                self.on_drop(s.id)
            s.close()
            event("session_closed", session=s.id[:6], reason=reason, mode=s.pipeline.mode,
                  age_s=round(self.clock() - s.created, 1))

    def create(self, pipeline, label: str, source_type: str, auto_context: bool) -> Session:
        now = self.clock()
        with self._lock:
            dropped = [(self._table.pop(sid), "idle") for sid in self._expired(now)]
            while len(self._table) >= self.max_sessions:
                dropped.append((self._table.popitem(last=False)[1], "evicted"))
            sid = secrets.token_hex(12)
            s = self._table[sid] = Session(sid, pipeline, label, source_type, auto_context, now)
        self._close(dropped)
        spec, sched = getattr(pipeline, "spec", None), getattr(pipeline, "scheduler", None)
        event("session_created", session=sid[:6], mode=pipeline.mode, exercise=spec.id if spec else "to_be_understood",
              scheduler=sched.mode if sched else "fixed", live=len(self._table))
        return s

    def get(self, sid: str) -> Session:
        """The live session, marked as used now. KeyError if unknown, finished, evicted or expired."""
        now = self.clock()
        with self._lock:
            dropped = [(self._table.pop(x), "idle") for x in self._expired(now)]
            s = self._table.get(sid)
            if s is not None:
                s.last_seen = now
        self._close(dropped)
        if s is None:
            raise KeyError(sid)
        return s

    def drop(self, sid: str, reason: str = "finished") -> bool:
        with self._lock:
            s = self._table.pop(sid, None)
        if s:
            self._close([(s, reason)])
        return s is not None

    def close_all(self, reason: str = "shutdown"):
        with self._lock:
            dropped = [(s, reason) for s in self._table.values()]
            self._table.clear()
        self._close(dropped)

    clear = close_all  # name used by existing tests

    def stats(self) -> dict:
        with self._lock:
            live = list(self._table.values())
        return {"live": len(live), "max": self.max_sessions, "idle_ttl_s": self.idle_ttl_s,
                "memory_bytes": sum(s.memory_bytes() for s in live)}
