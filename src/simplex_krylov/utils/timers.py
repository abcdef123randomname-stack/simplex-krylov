"""Simple timing context manager for instrumentation."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Generator


@contextmanager
def timer(label: str = "") -> Generator[dict, None, None]:
    """Context manager that records elapsed wall-clock time.

    Usage::

        with timer("my_operation") as t:
            do_something()
        print(t["elapsed_s"])

    Yields
    ------
    dict
        A dict with key ``"elapsed_s"`` set after the block completes.
    """
    result: dict = {"label": label, "elapsed_s": 0.0}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["elapsed_s"] = time.perf_counter() - start
