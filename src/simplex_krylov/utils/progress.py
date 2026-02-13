"""Lightweight terminal progress bar — no external dependencies."""

from __future__ import annotations

import sys
import time


class ProgressBar:
    """Simple in-place progress bar for terminal output.

    Usage::

        bar = ProgressBar(total=10000, prefix="Solving", width=30)
        for i in range(10000):
            bar.update(i + 1, suffix=f"obj={obj:.2e}")
        bar.finish("optimal in 4523 iters")
    """

    def __init__(
        self,
        total: int,
        prefix: str = "",
        width: int = 30,
        update_every: int = 0,
    ) -> None:
        self.total = total
        self.prefix = prefix
        self.width = width
        self._t0 = time.perf_counter()
        self._last_draw = 0.0
        # Auto-compute: for very large totals, don't redraw on every call
        self.update_every = update_every or max(1, total // 500)

    def update(self, current: int, suffix: str = "") -> None:
        """Redraw the progress bar at position *current* / *total*."""
        if current < self.total and current % self.update_every != 0:
            return  # skip redraw for performance

        elapsed = time.perf_counter() - self._t0
        frac = current / self.total if self.total > 0 else 1.0
        filled = int(self.width * frac)
        bar = "\u2588" * filled + "\u2591" * (self.width - filled)
        pct = frac * 100

        # Estimate remaining time
        if frac > 0 and elapsed > 0.5:
            eta = elapsed / frac * (1 - frac)
            time_str = f"{elapsed:.1f}s eta {eta:.1f}s"
        else:
            time_str = f"{elapsed:.1f}s"

        line = f"\r  {self.prefix} {current:>{len(str(self.total))}}/{self.total} [{bar}] {pct:5.1f}% | {time_str}"
        if suffix:
            line += f" | {suffix}"

        # Pad to overwrite any leftover chars from a longer previous line
        sys.stdout.write(line.ljust(140))
        sys.stdout.flush()

    def finish(self, message: str = "") -> None:
        """Clear the progress line and print a final status message."""
        elapsed = time.perf_counter() - self._t0
        if message:
            sys.stdout.write(f"\r  {self.prefix} {message} ({elapsed:.2f}s)\n")
        else:
            sys.stdout.write(f"\r  {self.prefix} done ({elapsed:.2f}s)\n")
        sys.stdout.flush()

    def clear(self) -> None:
        """Clear the progress line without printing a message."""
        sys.stdout.write("\r" + " " * 140 + "\r")
        sys.stdout.flush()
