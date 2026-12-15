"""Staged progress display for long-running LocalColab `run` and `restart` flows."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import StrEnum
from typing import TextIO

from localcolab.logging import sanitize_control_chars

_SPINNER_FRAMES: tuple[str, ...] = ("|", "/", "-", "\\")


class RunStage(StrEnum):
    """Ordered user-visible stages for `localcolab run` and `localcolab restart`."""

    RESOLVING_MODEL = "resolving model"
    PROVISIONING_RUNTIME = "provisioning runtime"
    DEPLOYING_AGENT = "deploying agent"
    DOWNLOADING_BUILD = "downloading build"
    DOWNLOADING_MODEL = "downloading model"
    STARTING_SERVER = "starting llama-server"
    OPENING_TUNNELS = "opening tunnels"
    READINESS_CHECKS = "readiness checks"
    READY = "ready"


def format_elapsed(seconds: float) -> str:
    """Format elapsed seconds compactly as e.g. `0s`, `14s`, or `1m 5s`."""
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes}m {secs}s" if secs else f"{minutes}m"
    hours, rem = divmod(total, 3600)
    minutes, _secs = divmod(rem, 60)
    return f"{hours}h {minutes}m" if minutes else f"{hours}h"


def format_bytes(num_bytes: int) -> str:
    """Format byte counts concisely in binary units."""
    value = max(0, int(num_bytes))
    if value < 1024:
        return f"{value} B"
    if value < 1024 * 1024:
        return f"{value / 1024:.1f} KiB"
    if value < 1024 * 1024 * 1024:
        return f"{value / (1024 * 1024):.1f} MiB"
    return f"{value / (1024 * 1024 * 1024):.2f} GiB"


def _render_bar(completed: int, total: int, width: int = 16) -> str:
    if total <= 0:
        return ""
    ratio = max(0.0, min(1.0, completed / total))
    filled = int(ratio * width)
    return f"[{'#' * filled}{'-' * (width - filled)}] {ratio * 100.0:5.1f}%"


class StageProgressReporter:
    """Thread-safe staged progress reporter with TTY spinner/bar and plain non-TTY output."""

    def __init__(
        self,
        *,
        stream: TextIO | None = None,
        is_tty: bool | None = None,
        verbose: bool = False,
        tick_interval: float = 0.25,
        monotonic_fn: Callable[[], float] | None = None,
    ) -> None:
        self._stream: TextIO = stream if stream is not None else sys.stderr
        if is_tty is None:
            isatty = getattr(self._stream, "isatty", None)
            detected_tty = bool(isatty()) if callable(isatty) else False
        else:
            detected_tty = is_tty
        self._verbose = verbose
        self._interactive = detected_tty and not verbose
        self._tick_interval = max(0.05, min(0.5, tick_interval))
        self._monotonic: Callable[[], float] = (
            monotonic_fn if monotonic_fn is not None else time.monotonic
        )

        self._lock = threading.RLock()
        self._active_stage: str | None = None
        self._stage_started_at: float = 0.0
        self._detail: str | None = None
        self._completed_bytes: int | None = None
        self._total_bytes: int | None = None
        self._spinner_idx: int = 0
        self._last_plain_pct_bucket: int = -1
        self._last_rendered_sec: int = -1
        self._closed = False

        self._stop_ticker = threading.Event()
        self._ticker_thread: threading.Thread | None = None
        if self._interactive:
            self._ticker_thread = threading.Thread(
                target=self._ticker_loop,
                name="localcolab-progress-ticker",
                daemon=True,
            )
            self._ticker_thread.start()

    @property
    def is_interactive(self) -> bool:
        return self._interactive

    @property
    def active_stage(self) -> str | None:
        with self._lock:
            return self._active_stage

    def _write(self, text: str) -> None:
        try:
            self._stream.write(text)
            self._stream.flush()
        except OSError:
            pass

    def _format_active_line(self, *, frame: str) -> str:
        assert self._active_stage is not None
        elapsed = format_elapsed(self._monotonic() - self._stage_started_at)
        parts = [f"{frame} {self._active_stage}..."]
        if (
            self._completed_bytes is not None
            and self._total_bytes is not None
            and self._total_bytes > 0
        ):
            bar = _render_bar(self._completed_bytes, self._total_bytes)
            parts.append(
                f"{bar} ({format_bytes(self._completed_bytes)} / {format_bytes(self._total_bytes)})"
            )
        elif self._completed_bytes is not None and self._completed_bytes > 0:
            parts.append(format_bytes(self._completed_bytes))
        if self._detail:
            parts.append(sanitize_control_chars(self._detail))
        parts.append(f"({elapsed})")
        return " ".join(parts)

    def _render_tty_line(self, *, force: bool = False) -> None:
        if not self._interactive or self._active_stage is None:
            return
        elapsed_sec = max(0, int(self._monotonic() - self._stage_started_at))
        if not force and elapsed_sec == self._last_rendered_sec:
            # Still advance spinner on every tick so motion is visible.
            pass
        self._last_rendered_sec = elapsed_sec
        frame = _SPINNER_FRAMES[self._spinner_idx % len(_SPINNER_FRAMES)]
        self._spinner_idx += 1
        line = self._format_active_line(frame=frame)
        self._write(f"\r\x1b[2K{line}")

    def _ticker_loop(self) -> None:
        while not self._stop_ticker.wait(timeout=self._tick_interval):
            with self._lock:
                if self._closed:
                    break
                if self._active_stage is not None:
                    self._render_tty_line()

    def start_stage(self, stage: RunStage | str, detail: str | None = None) -> None:
        """Begin a named stage (finishing any prior active stage silently if still open)."""
        stage_name = stage.value if isinstance(stage, RunStage) else str(stage)
        with self._lock:
            if self._closed:
                return
            if self._active_stage is not None:
                self.finish_stage()
            self._active_stage = stage_name
            self._stage_started_at = self._monotonic()
            self._detail = detail
            self._completed_bytes = None
            self._total_bytes = None
            self._last_plain_pct_bucket = -1
            self._last_rendered_sec = -1
            if self._interactive:
                self._render_tty_line(force=True)
            else:
                suffix = f": {sanitize_control_chars(detail)}" if detail else ""
                self._write(f"[stage] {stage_name}...{suffix}\n")

    def update(
        self,
        detail: str | None = None,
        *,
        completed_bytes: int | None = None,
        total_bytes: int | None = None,
    ) -> None:
        """Update progress detail or byte counters for the currently active stage."""
        with self._lock:
            if self._closed or self._active_stage is None:
                return
            if detail is not None:
                self._detail = detail
            if completed_bytes is not None:
                self._completed_bytes = max(0, completed_bytes)
            if total_bytes is not None:
                self._total_bytes = max(0, total_bytes)

            if self._interactive:
                self._render_tty_line(force=True)
            elif (
                self._completed_bytes is not None
                and self._total_bytes is not None
                and self._total_bytes > 0
            ):
                pct = int((self._completed_bytes * 100) / self._total_bytes)
                bucket = min(100, (pct // 25) * 25)
                if bucket > self._last_plain_pct_bucket and bucket > 0:
                    self._last_plain_pct_bucket = bucket
                    self._write(
                        f"  {self._active_stage}: {bucket}% "
                        f"({format_bytes(self._completed_bytes)} / "
                        f"{format_bytes(self._total_bytes)})\n"
                    )

    def finish_stage(
        self,
        stage: RunStage | str | None = None,
        detail: str | None = None,
    ) -> None:
        """Mark the current (or named) stage complete with its elapsed time."""
        with self._lock:
            if self._closed:
                return
            target = (
                stage.value
                if isinstance(stage, RunStage)
                else (str(stage) if stage is not None else self._active_stage)
            )
            if target is None:
                return
            elapsed = (
                format_elapsed(self._monotonic() - self._stage_started_at)
                if self._active_stage == target
                else "0s"
            )
            self._active_stage = None
            self._detail = None
            self._completed_bytes = None
            self._total_bytes = None
            suffix = f" - {sanitize_control_chars(detail)}" if detail else ""
            prefix = "\r\x1b[2K" if self._interactive else ""
            self._write(f"{prefix}[done] {target} ({elapsed}){suffix}\n")

    def fail_stage(
        self,
        stage: RunStage | str | None = None,
        detail: str | None = None,
    ) -> None:
        """Mark the current (or named) stage failed, naming the stage explicitly."""
        with self._lock:
            if self._closed:
                return
            target = (
                stage.value
                if isinstance(stage, RunStage)
                else (str(stage) if stage is not None else self._active_stage)
            )
            if target is None:
                return
            elapsed = (
                format_elapsed(self._monotonic() - self._stage_started_at)
                if self._active_stage == target
                else "0s"
            )
            self._active_stage = None
            self._detail = None
            self._completed_bytes = None
            self._total_bytes = None
            suffix = f": {sanitize_control_chars(detail)}" if detail else ""
            prefix = "\r\x1b[2K" if self._interactive else ""
            self._write(f"{prefix}[FAIL] {target} ({elapsed}){suffix}\n")

    @contextmanager
    def stage(
        self,
        stage: RunStage | str,
        detail: str | None = None,
    ) -> Iterator[None]:
        """Context manager starting `stage` and marking it done or failed on exit."""
        self.start_stage(stage, detail=detail)
        try:
            yield
        except BaseException as exc:
            self.fail_stage(stage, detail=str(exc) or exc.__class__.__name__)
            raise
        else:
            self.finish_stage(stage)

    def close(self) -> None:
        """Stop any background ticker thread cleanly (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._active_stage = None
            self._stop_ticker.set()
            thread = self._ticker_thread
            self._ticker_thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
