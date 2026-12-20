import json
import os

from app.core.state import StateStore


def test_state_generates_and_persists_api_key(tmp_path):
    file = tmp_path / "state.json"
    store = StateStore(file)
    first = store.get("api_key")
    assert first.startswith("lc-")
    assert file.exists()
    assert os.stat(file).st_mode & 0o777 == 0o600
    loaded = StateStore(file)
    assert loaded.get("api_key") == first


def test_state_rotate_key_and_metrics(tmp_path):
    store = StateStore(tmp_path / "state.json")
    first = store.get("api_key")
    second = store.rotate_api_key()
    assert second != first
    store.increment_metrics(requests=1, tokens=12, speed=4.2)
    state = store.snapshot()
    assert state["session"]["request_count"] == 1
    assert state["session"]["token_count"] == 12
    assert state["session"]["generation_speed"] == 4.2
