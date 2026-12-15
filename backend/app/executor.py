# A note at the top: this file runs calculations either in a thread (light) or in another process (heavy).
"""Compute execution helpers for pure functions in app/spc/.

- run_light: short calculations (< ~200 ms) -> threadpool.
- run_heavy: simulations / distribution fits (> ~200 ms) -> shared ProcessPoolExecutor.
Functions passed to run_heavy must be module-level (picklable) and pure.
"""
# Import asyncio, Python's tool for asynchronous work.
import asyncio
# Import ProcessPoolExecutor, which runs work in separate processes.
from concurrent.futures import ProcessPoolExecutor
# Import the types for functions and values.
from typing import Any, Callable

# Import the helper that runs a function in a thread without blocking.
from fastapi.concurrency import run_in_threadpool

# Keep the pool of processes; it is empty until started.
_pool: ProcessPoolExecutor | None = None


# Define the function that starts the pool.
def start_pool(max_workers: int | None = None) -> None:
    # Say that the shared pool variable is changed here.
    global _pool
    # If the pool does not exist yet, do the next line.
    if _pool is None:
        # Create the pool with the given number of workers.
        _pool = ProcessPoolExecutor(max_workers=max_workers)


# Define the function that stops the pool.
def shutdown_pool() -> None:
    # Say that the shared pool variable is changed here.
    global _pool
    # If the pool exists, do the next lines.
    if _pool is not None:
        # Stop it, wait for work to finish and cancel work that has not started.
        _pool.shutdown(wait=True, cancel_futures=True)
        # Forget the pool.
        _pool = None


# Define the function that runs a short calculation in a thread.
async def run_light(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    # Run the function in a thread and wait for the result.
    return await run_in_threadpool(fn, *args, **kwargs)


# Define the function that runs a long calculation in another process.
async def run_heavy(fn: Callable[..., Any], *args: Any) -> Any:
    # If the pool was not started, do the next line.
    if _pool is None:
        # Raise an error saying the pool is not started.
        raise RuntimeError("process pool not started")
    # Run the function in the pool and wait for the result.
    return await asyncio.get_running_loop().run_in_executor(_pool, fn, *args)


# Define the function that chooses between light and heavy by itself.
async def run_auto(fn: Callable[..., Any], *args: Any, heavy: bool = False) -> Any:
    # A note: use heavy work when expected to take longer than about 200 ms and the pool runs.
    """run_heavy when the work is expected to exceed ~200 ms and the process pool is running, otherwise run_light."""
    # If the work is heavy and the pool exists, do the next line.
    if heavy and _pool is not None:
        # Run it in the pool.
        return await run_heavy(fn, *args)
    # Otherwise run it in a thread.
    return await run_light(fn, *args)
