"""Sans-IO virtual-clock scheduler and playout sample clock."""

import copy
import heapq
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from crosstalk.models import HeardSegment, SaidSegment


@dataclass(frozen=True)
class ScheduledEvent:
    ts_ms: int
    seq: int
    kind: str
    payload: dict[str, Any]
    handler: "Handler | None"


Handler = Callable[[ScheduledEvent], None]


class DeterministicScheduler:
    """Fires events in `(ts_ms, seq)` order, where `seq` is insertion order.

    Handlers must draw all randomness from `rng` for a run to replay from its seed.
    """

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.now_ms = 0
        self.event_log: list[dict[str, Any]] = []
        self._queue: list[tuple[int, int, ScheduledEvent]] = []
        self._next_seq = 0

    def schedule_at(
        self, ts_ms: int, kind: str, payload: dict[str, Any], handler: Handler | None = None
    ) -> None:
        if ts_ms < self.now_ms:
            raise ValueError(f"cannot schedule {kind!r} at {ts_ms} ms: now is {self.now_ms} ms")
        event = ScheduledEvent(ts_ms, self._next_seq, kind, payload, handler)
        self._next_seq += 1
        heapq.heappush(self._queue, (event.ts_ms, event.seq, event))

    def schedule_after(
        self, delay_ms: int, kind: str, payload: dict[str, Any], handler: Handler | None = None
    ) -> None:
        self.schedule_at(self.now_ms + delay_ms, kind, payload, handler)

    def run_until_idle(self) -> None:
        while self._queue:
            _, _, event = heapq.heappop(self._queue)
            self.now_ms = event.ts_ms
            self.event_log.append(
                {
                    "seq": event.seq,
                    "ts_ms": event.ts_ms,
                    "kind": event.kind,
                    # Handlers may mutate the payload; the log records what was fired.
                    "payload": copy.deepcopy(event.payload),
                }
            )
            if event.handler is not None:
                event.handler(event)

    def event_log_json(self) -> str:
        return json.dumps(self.event_log, sort_keys=True, separators=(",", ":"))


class PlayoutClock:
    @staticmethod
    def compute_heard(said: SaidSegment, barge_in_ms: int | None) -> HeardSegment:
        """Split `said` at the barge-in. A word counts as heard only if it played to its end."""
        interrupted = barge_in_ms is not None and barge_in_ms < said.end_ms
        cut_ms = max(said.start_ms, barge_in_ms) if interrupted else said.end_ms
        return HeardSegment(
            turn_id=said.turn_id,
            heard_text=" ".join(w.text for w in said.words if w.end_ms <= cut_ms),
            truncated_text=" ".join(w.text for w in said.words if w.end_ms > cut_ms),
            start_ms=said.start_ms,
            played_end_ms=cut_ms,
            samples_sent=round((said.end_ms - said.start_ms) * said.sample_rate / 1000),
            samples_heard=round((cut_ms - said.start_ms) * said.sample_rate / 1000),
            interrupted=interrupted,
            critical_words_heard=all(w.end_ms <= cut_ms for w in said.words if w.critical),
        )
