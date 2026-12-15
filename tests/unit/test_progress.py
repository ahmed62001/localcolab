"""Unit tests for staged progress reporting in TTY, non-TTY, and verbose modes."""

from __future__ import annotations

import io
import time

import pytest

from localcolab.progress import RunStage, StageProgressReporter, format_bytes, format_elapsed


def test_format_helpers() -> None:
    assert format_elapsed(0.0) == "0s"
    assert format_elapsed(14.9) == "14s"
    assert format_elapsed(65.0) == "1m 5s"
    assert format_elapsed(3600.0) == "1h"
    assert format_bytes(512) == "512 B"
    assert format_bytes(2048) == "2.0 KiB"
    assert format_bytes(5 * 1024 * 1024) == "5.0 MiB"
    assert format_bytes(2 * 1024 * 1024 * 1024) == "2.00 GiB"


def test_tty_progress_ticks_elapsed_and_renders_bar_and_spinner() -> None:
    buf = io.StringIO()
    now = [0.0]

    def _monotonic() -> float:
        return now[0]

    reporter = StageProgressReporter(
        stream=buf,
        is_tty=True,
        verbose=False,
        tick_interval=0.1,
        monotonic_fn=_monotonic,
    )
    try:
        reporter.start_stage(RunStage.PROVISIONING_RUNTIME, detail="T4")
        time.sleep(0.15)
        now[0] = 2.0
        time.sleep(0.25)
        reporter.finish_stage(RunStage.PROVISIONING_RUNTIME)

        reporter.start_stage(RunStage.DOWNLOADING_MODEL)
        reporter.update(
            detail="model.gguf",
            completed_bytes=512 * 1024 * 1024,
            total_bytes=1024 * 1024 * 1024,
        )
        now[0] = 5.0
        reporter.update(
            detail="model.gguf",
            completed_bytes=1024 * 1024 * 1024,
            total_bytes=1024 * 1024 * 1024,
        )
        reporter.finish_stage(RunStage.DOWNLOADING_MODEL)
    finally:
        reporter.close()

    out = buf.getvalue()
    assert "\x1b[2K" in out
    assert "provisioning runtime..." in out
    assert "(2s)" in out
    assert "[done] provisioning runtime" in out
    assert "downloading model..." in out
    assert "50.0%" in out
    assert "512.0 MiB / 1.00 GiB" in out
    assert "100.0%" in out
    assert "[done] downloading model" in out


def test_tty_failure_names_stage_and_preserves_error() -> None:
    buf = io.StringIO()
    now = [10.0]

    reporter = StageProgressReporter(
        stream=buf,
        is_tty=True,
        verbose=False,
        tick_interval=0.1,
        monotonic_fn=lambda: now[0],
    )
    try:
        with pytest.raises(RuntimeError, match="boom"):
            with reporter.stage(RunStage.OPENING_TUNNELS):
                now[0] = 13.0
                raise RuntimeError("boom")
    finally:
        reporter.close()

    out = buf.getvalue()
    assert "[FAIL] opening tunnels (3s): boom" in out


def test_non_tty_progress_emits_plain_lines_without_ansi_or_cr() -> None:
    buf = io.StringIO()
    now = [0.0]

    reporter = StageProgressReporter(
        stream=buf,
        is_tty=False,
        verbose=False,
        monotonic_fn=lambda: now[0],
    )
    try:
        reporter.start_stage(RunStage.RESOLVING_MODEL, detail="org/repo")
        now[0] = 1.0
        reporter.finish_stage(RunStage.RESOLVING_MODEL)

        reporter.start_stage(RunStage.DOWNLOADING_MODEL)
        reporter.update(completed_bytes=250, total_bytes=1000)
        reporter.update(completed_bytes=500, total_bytes=1000)
        reporter.update(completed_bytes=1000, total_bytes=1000)
        now[0] = 4.0
        reporter.finish_stage(RunStage.DOWNLOADING_MODEL)
    finally:
        reporter.close()

    out = buf.getvalue()
    assert "\x1b" not in out
    assert "\r" not in out
    assert "[stage] resolving model...: org/repo" in out
    assert "[done] resolving model (1s)" in out
    assert "downloading model: 25%" in out
    assert "downloading model: 50%" in out
    assert "downloading model: 100%" in out
    assert "[done] downloading model (3s)" in out


def test_verbose_mode_disables_tty_spinner_and_keeps_plain_lines() -> None:
    buf = io.StringIO()
    reporter = StageProgressReporter(
        stream=buf,
        is_tty=True,
        verbose=True,
        monotonic_fn=lambda: 0.0,
    )
    try:
        assert reporter.is_interactive is False
        with reporter.stage(RunStage.STARTING_SERVER):
            pass
    finally:
        reporter.close()

    out = buf.getvalue()
    assert "\x1b" not in out
    assert "\r" not in out
    assert "[stage] starting llama-server..." in out
    assert "[done] starting llama-server (0s)" in out


def test_all_nine_run_stages_defined() -> None:
    stages = [stage.value for stage in RunStage]
    assert stages == [
        "resolving model",
        "provisioning runtime",
        "deploying agent",
        "downloading build",
        "downloading model",
        "starting llama-server",
        "opening tunnels",
        "readiness checks",
        "ready",
    ]
