"""Bounded concurrent task runner preserving deterministic input order."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Callable, Sequence, TypeVar

from config import Config

T = TypeVar("T")
R = TypeVar("R")


def effective_provider_concurrency(requested: int | None = None) -> int:
    """Clamp requested worker count to ``[1, Config.PIPELINE_PROVIDER_CONCURRENCY]``."""

    cap = Config.PIPELINE_PROVIDER_CONCURRENCY
    if type(cap) is not int or cap < 1:
        raise ValueError("PIPELINE_PROVIDER_CONCURRENCY must be a positive integer")
    if requested is None:
        return cap
    if type(requested) is not int or requested < 1:
        raise ValueError("concurrency must be a positive integer")
    return min(requested, cap)


def run_bounded_tasks(
    items: Sequence[T],
    worker: Callable[[T], R],
    *,
    concurrency: int | None = None,
    thread_name_prefix: str = "pdfx-llm",
) -> list[R]:
    """Execute ``worker`` over ``items`` with bounded overlap and input-order results.

    Never submits more than ``effective_provider_concurrency(concurrency)``
    in-flight tasks. On any exception (including ``StageControlError``), cancels
    unstarted futures and drains all running worker calls before propagating so
    token accounting and shared state cannot mutate after the caller unwinds.
    """

    limit = effective_provider_concurrency(concurrency)
    if not items:
        return []
    if limit == 1 or len(items) == 1:
        return [worker(item) for item in items]

    results: dict[int, R] = {}
    pending = {}
    next_index = 0
    pool = ThreadPoolExecutor(
        max_workers=min(limit, len(items)),
        thread_name_prefix=thread_name_prefix,
    )
    try:
        while pending or next_index < len(items):
            while next_index < len(items) and len(pending) < limit:
                future = pool.submit(worker, items[next_index])
                pending[future] = next_index
                next_index += 1
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=pending.__getitem__):
                index = pending.pop(future)
                results[index] = future.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    return [results[index] for index in range(len(items))]
