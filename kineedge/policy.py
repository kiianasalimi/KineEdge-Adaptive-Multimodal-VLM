"""Pose-inference policy interface. Phase 2 only wraps today's fixed and adaptive schedulers, unchanged (D-10).

A later adaptive policy (Phase 6) implements the same `decide` and can use the reserved context it needs.
`next_due_ms` is advisory: the earliest frame time at which the next pose call can run in the current state.
In the adaptive policy's rest state, motion can bring it forward, so clients must not stop sending frames on it
until Phase 6 defines that protocol.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from .scheduler import Scheduler, SchedulerConfig


@dataclass(frozen=True)
class Decision:
    run_pose: bool
    state: str
    target_hz: float
    next_due_ms: int | None


class Policy(Protocol):
    mode: str
    transitions: int

    def decide(self, t: int, motion: float, tracking_ok: bool, rep_active: bool) -> Decision: ...


class SchedulerPolicy:
    """The hackathon Scheduler behind the Policy interface."""

    def __init__(self, mode: str, cfg: SchedulerConfig = SchedulerConfig()):
        self.scheduler = Scheduler(mode, cfg)
        self.cfg = cfg

    mode = property(lambda self: self.scheduler.mode)
    state = property(lambda self: self.scheduler.state)
    transitions = property(lambda self: self.scheduler.transitions)

    def next_due_ms(self) -> int | None:
        last = self.scheduler.last_pose_t
        if last is None:
            return None
        return int(math.ceil(last + 1000.0 / self.scheduler.target_hz() - self.cfg.tolerance_ms))

    def decide(self, t: int, motion: float, tracking_ok: bool, rep_active: bool) -> Decision:
        run = self.scheduler.decide(t, motion, tracking_ok, rep_active)
        return Decision(run, self.scheduler.state, self.scheduler.target_hz(), self.next_due_ms())
