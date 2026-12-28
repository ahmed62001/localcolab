import asyncio

from app.agent.runner import AgentOutputParser
from app.core.events import EventBus


def test_agent_output_parser_handles_progress_and_results():
    event = AgentOutputParser.parse_line('LOCALCOLAB_EVENT={"phase":"building","progress":40,"message":"Building"}')
    assert event["phase"] == "building"
    result = AgentOutputParser.parse_line('LOCALCOLAB_RESULT={"gpu_name":"T4"}')
    assert result["result"]["gpu_name"] == "T4"
    assert AgentOutputParser.parse_line("ordinary log") is None


def test_event_bus_delivers_and_retains_events():
    async def run():
        bus = EventBus(max_history=2)
        queue = await bus.subscribe()
        await bus.publish({"type": "log", "message": "one"})
        await bus.publish({"type": "log", "message": "two"})
        await bus.publish({"type": "log", "message": "three"})
        assert (await queue.get())["message"] == "one"
        assert len(bus.history) == 2
        await bus.unsubscribe(queue)
    asyncio.run(run())


def test_agent_template_renders_valid_python_and_auto_quantization(tmp_path, monkeypatch):
    import ast
    from types import SimpleNamespace
    import app.agent.runner as runner

    monkeypatch.setattr(runner, "settings", SimpleNamespace(
        build_cache=tmp_path / "missing-build.tar.gz", jobs_dir=tmp_path / "jobs"
    ))
    path = runner.AgentScriptBuilder().build("org/model-name", "__auto__", False)
    source = path.read_text("utf-8")
    ast.parse(source)
    assert "__CONFIG_JSON__" not in source
    assert '"filename": "__auto__"' in source
    assert "choose_gguf_file" in source


def test_agent_runtime_reduces_concurrency_before_context(tmp_path, monkeypatch):
    import ast
    from types import SimpleNamespace
    import app.agent.runner as runner

    monkeypatch.setattr(runner, "settings", SimpleNamespace(
        build_cache=tmp_path / "missing-build.tar.gz", jobs_dir=tmp_path / "jobs"
    ))
    path = runner.AgentScriptBuilder().build("org/model-name", "model.gguf", False)
    namespace = {"__name__": "localcolab_agent_test"}
    exec(compile(path.read_text("utf-8"), str(path), "exec"), namespace)

    small_model = tmp_path / "small.gguf"
    small_model.touch()
    with small_model.open("r+b") as handle:
        handle.truncate(2 * 1024 ** 3)
    parallel_small, context_small, _ = namespace["choose_runtime"](small_model, 16, 15)

    medium_model = tmp_path / "medium.gguf"
    medium_model.touch()
    with medium_model.open("r+b") as handle:
        handle.truncate(4 * 1024 ** 3)
    parallel_medium, context_medium, _ = namespace["choose_runtime"](medium_model, 16, 15)

    large_model = tmp_path / "large.gguf"
    large_model.touch()
    with large_model.open("r+b") as handle:
        handle.truncate(8 * 1024 ** 3)
    parallel_large, context_large, _ = namespace["choose_runtime"](large_model, 16, 15)

    # Dynamic AUTO sizing under default Agent preset (2-slot cap, 131072 per-slot floor, up to 4096 headroom;
    # non-GGUF fixtures use conservative q8_0 fallback):
    # - 2 GB (17 KB/tok) on 16 GB -> 262144 total, 2 slots x 131072
    # - 4 GB (68 KB/tok) on 16 GB -> 131072 base + 4096 headroom = 135168 total, 1 slot x 135168
    # - 8 GB (102 KB/tok) on 16 GB -> 65536 base + 1024 headroom = 66560 total, 1 slot x 66560
    assert parallel_small == 2 and context_small == 262144
    assert parallel_medium == 1 and context_medium == 135168
    assert parallel_large == 1 and context_large == 66560
    assert context_small // parallel_small >= 131072
    assert context_medium // parallel_medium >= 131072
    assert context_large // parallel_large >= 65536

    # On 24 GB VRAM with a small model, Agent AUTO caps at 2 slots (131072/slot).
    parallel_l4, context_l4, _ = namespace["choose_runtime"](small_model, 24, 22)
    assert parallel_l4 == 2 and context_l4 == 262144
    assert context_l4 // parallel_l4 >= 65536


def test_agent_output_parser_preserves_step_progress():
    event = AgentOutputParser.parse_line(
        'LOCALCOLAB_EVENT={"phase":"downloading_model","progress":81,"step_progress":65,"message":"Downloading (65%)"}'
    )
    assert event["phase"] == "downloading_model"
    assert event["step_progress"] == 65
    assert event["progress"] == 81
