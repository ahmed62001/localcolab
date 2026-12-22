import json
import sys
import types
from pathlib import Path


def _load_bootstrap_namespace(tmp_path: Path, repo_id: str = "org/model-repo", filename: str = "model-Q4_K_M.gguf"):
    template_path = Path(__file__).resolve().parents[1] / "backend" / "app" / "agent" / "bootstrap_template.py"
    template = template_path.read_text("utf-8")
    config = {"repo_id": repo_id, "filename": filename}
    rendered = template.replace("__CONFIG_JSON__", repr(json.dumps(config)))
    ns: dict = {}
    exec(compile(rendered, str(template_path), "exec"), ns)
    ns["MODEL_DIR"] = tmp_path
    return ns


def _install_fake_hf_hub(monkeypatch, *, exercise_xet_progress=True):
    fake_mod = types.ModuleType("huggingface_hub")

    def hf_hub_download(repo_id, filename, local_dir, tqdm_class=None):
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"gguf")
        if tqdm_class is not None and exercise_xet_progress:
            with tqdm_class(
                desc=filename,
                total=1000,
                initial=0,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                name="huggingface_hub.xet_get",
            ) as bar:
                bar.set_description(f"Fetching {filename}")
                bar.set_postfix_str("42.0MB/s")
                bar.set_postfix(speed="42MB/s")
                for _ in range(4):
                    bar.update(250)
                bar.close()
        return str(target)

    fake_mod.hf_hub_download = hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)


def test_model_download_xet_progress_pattern_emits_byte_percentages(tmp_path, monkeypatch):
    filename = "model-Q4_K_M.gguf"
    ns = _load_bootstrap_namespace(tmp_path, filename=filename)
    events = []

    def record_emit(phase, message, progress=None, step_progress=None):
        events.append({
            "phase": phase,
            "message": message,
            "progress": progress,
            "step_progress": step_progress,
        })

    ns["emit"] = record_emit
    _install_fake_hf_hub(monkeypatch)

    model_path, resolved_name = ns["download_model"](15.0)
    assert model_path == tmp_path / filename
    assert resolved_name == filename
    assert model_path.exists()

    dl_events = [e for e in events if e["phase"] == "downloading_model"]
    step_pcts = [e["step_progress"] for e in dl_events if e["step_progress"] is not None]
    assert step_pcts == [0, 25, 50, 75, 99, 100]

    progress_vals = [e["progress"] for e in dl_events if e["progress"] is not None]
    assert progress_vals[0] == 72
    assert progress_vals[-1] == 86
    assert progress_vals == sorted(progress_vals)


def test_progress_tqdm_subclasses_real_tqdm_and_handles_unknown_kwargs(tmp_path):
    import tqdm

    ns = _load_bootstrap_namespace(tmp_path)
    events = []
    ns["emit"] = lambda phase, message, progress=None, step_progress=None: events.append(
        {"phase": phase, "message": message, "progress": progress, "step_progress": step_progress}
    )

    progress_cls = ns["_build_progress_tqdm_class"]()
    assert issubclass(progress_cls, tqdm.tqdm)

    with progress_cls(total=100, unknown_future_kwarg="x", name="huggingface_hub.xet_get") as bar:
        bar.update(50)
        bar.set_postfix_str("10MB/s")
        bar.set_description("test")
        bar.reset(total=200)
        bar.update(100)
        bar.close()

    assert [e["step_progress"] for e in events] == [50]

    fallback_cls = ns["_FallbackTqdm"]
    with fallback_cls(total=100, initial=10, desc="init") as fb:
        fb.update(40)
        assert fb.n == 50
        fb.set_description("new desc")
        assert fb.desc == "new desc"
        fb.set_description_str("str desc")
        assert fb.desc == "str desc"
        fb.set_postfix(speed="5MB/s")
        fb.set_postfix_str("5MB/s")
        fb.refresh()
        fb.clear()
        fb.reset(total=200)
        assert fb.n == 0
        assert fb.total == 200
        fb.close()


def test_throwing_progress_sink_does_not_fail_download(tmp_path, monkeypatch):
    filename = "model-Q4_K_M.gguf"
    ns = _load_bootstrap_namespace(tmp_path, filename=filename)

    def broken_emit(*args, **kwargs):
        raise RuntimeError("progress sink failed")

    ns["emit"] = broken_emit
    _install_fake_hf_hub(monkeypatch)

    model_path, resolved_name = ns["download_model"](15.0)
    assert model_path == tmp_path / filename
    assert resolved_name == filename
    assert model_path.exists()


def test_model_download_progress_is_monotonic_across_reset_and_bars(tmp_path):
    ns = _load_bootstrap_namespace(tmp_path)
    events = []
    ns["emit"] = lambda phase, message, progress=None, step_progress=None: events.append(
        {"phase": phase, "message": message, "progress": progress, "step_progress": step_progress}
    )

    progress_cls = ns["_build_progress_tqdm_class"]()

    with progress_cls(total=100, name="huggingface_hub.xet_get") as bar1:
        bar1.update(30)
        bar1.update(30)  # 60%
        bar1.reset(total=100)
        bar1.update(10)  # 10% after reset -> must NOT emit backwards
        bar1.update(45)  # 55% after reset -> must NOT emit backwards
        bar1.update(15)  # 70% -> advances high-water mark

    with progress_cls(total=100, name="huggingface_hub.xet_get") as bar2:
        bar2.update(20)  # 20% on a new bar -> must NOT emit backwards
        bar2.update(65)  # 85% -> advances high-water mark

    step_pcts = [e["step_progress"] for e in events]
    assert step_pcts == [30, 60, 70, 85]
    assert step_pcts == sorted(step_pcts)
