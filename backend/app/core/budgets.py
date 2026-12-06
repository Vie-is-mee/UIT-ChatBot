"""Monotonic request-wide deadlines, substage caps, and cancellation tokens."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Callable

from app.core.errors import BudgetExceededError


@dataclass
class RequestBudget:
    total_seconds: float = 20.0
    finalization_reserve_seconds: float = 1.5
    max_generator_calls: int = 1
    max_embedding_calls: int = 1
    max_web_fetches: int = 0
    clock: Callable[[], float] = time.monotonic
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        self.started_at: float = self.clock()
        self.deadline: float = self.started_at + max(0.05, self.total_seconds)
        self.generator_calls: int = 0
        self.embedding_calls: int = 0
        self.web_fetches: int = 0

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def cancel(self) -> None:
        self.cancel_event.set()

    def elapsed_ms(self) -> float:
        return max(0.0, (self.clock() - self.started_at) * 1000.0)

    def remaining_seconds(self, *, reserve_finalization: bool = True) -> float:
        rem = self.deadline - self.clock()
        if reserve_finalization:
            rem -= self.finalization_reserve_seconds
        return max(0.0, rem)

    def substage_timeout(self, cap_seconds: float, *, reserve_finalization: bool = True) -> float:
        rem = self.remaining_seconds(reserve_finalization=reserve_finalization)
        if rem <= 0.0:
            raise BudgetExceededError("Request deadline exceeded before substage.")
        return min(cap_seconds, rem)

    def check_active(self) -> None:
        if self.is_cancelled:
            raise asyncio.CancelledError("Request was cancelled.")
        if self.clock() >= self.deadline:
            raise BudgetExceededError("Request deadline exceeded.")

    def consume_generator_call(self) -> None:
        if self.generator_calls >= self.max_generator_calls:
            raise BudgetExceededError("Generator call budget exceeded.")
        self.generator_calls += 1

    def consume_embedding_call(self) -> None:
        if self.embedding_calls >= self.max_embedding_calls:
            raise BudgetExceededError("Embedding call budget exceeded.")
        self.embedding_calls += 1
