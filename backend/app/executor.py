"""Compute execution helpers for pure functions in app/spc/.

- run_light: short calculations (< ~200 ms) -> threadpool.
- run_heavy: simulations / distribution fits (> ~200 ms) -> shared ProcessPoolExecutor.
Functions passed to run_heavy must be module-level (picklable) and pure.
"""
import asyncio
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable

from fastapi.concurrency import run_in_threadpool

_pool: ProcessPoolExecutor | None = None


def start_pool(max_workers: int | None = None) -> None:
    global _pool
    if _pool is None:
        _pool = ProcessPoolExecutor(max_workers=max_workers)


def shutdown_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.shutdown(wait=True, cancel_futures=True)
        _pool = None


async def run_light(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    return await run_in_threadpool(fn, *args, **kwargs)


async def run_heavy(fn: Callable[..., Any], *args: Any) -> Any:
    if _pool is None:
        raise RuntimeError("process pool not started")
    return await asyncio.get_running_loop().run_in_executor(_pool, fn, *args)


async def run_auto(fn: Callable[..., Any], *args: Any, heavy: bool = False) -> Any:
    """run_heavy when the work is expected to exceed ~200 ms and the process pool is running, otherwise run_light."""
    if heavy and _pool is not None:
        return await run_heavy(fn, *args)
    return await run_light(fn, *args)
