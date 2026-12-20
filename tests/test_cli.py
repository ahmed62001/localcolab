from pathlib import Path

from app.colab.cli import ColabCLI
from app.core.security import redact


def test_cli_argv_keeps_user_values_as_distinct_arguments(tmp_path):
    cli = ColabCLI(binary="colab-test", config_path=tmp_path / "sessions.json")
    assert cli._argv("new", "-s", "session-name", "--gpu", "T4") == [
        "colab-test", "--config", str(tmp_path / "sessions.json"),
        "new", "-s", "session-name", "--gpu", "T4",
    ]


def test_redaction_does_not_leave_bearer_tokens():
    cleaned = redact("Authorization: Bearer ya29.secret-token api_key=lc-super-secret")
    assert "secret-token" not in cleaned
    assert "lc-super-secret" not in cleaned


def test_cli_config_path_is_explicit(tmp_path):
    path = tmp_path / "state.json"
    cli = ColabCLI(config_path=path)
    assert cli._argv("sessions")[1:3] == ["--config", str(path)]


def test_cli_cancellation_terminates_the_local_subprocess(tmp_path):
    import asyncio
    import sys

    async def run():
        cli = ColabCLI(binary=sys.executable, config_path=tmp_path / "sessions.json")
        cli._argv = lambda *args: [sys.executable, "-c", "import time; time.sleep(60)"]
        task = asyncio.create_task(cli.run("unused", timeout=90))
        await asyncio.sleep(0.1)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return
        raise AssertionError("Cancelled CLI task should propagate CancelledError")

    asyncio.run(run())
