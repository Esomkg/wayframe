"""Tests for what the deployed API relies on: prebuilt scenes and a store that never breaks replans."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient

from wayframe.api.app import app
from wayframe.api.store import TelemetryStore
from wayframe.planner import closed_loop


def test_prebuilt_scenes_match_driven_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = closed_loop.load_driven_scene("soma-construction-zone")
    playback = closed_loop.load_playback("soma-construction-zone")
    caches = [closed_loop.load_driven_scene, closed_loop.load_playback, closed_loop._prebuilt_scenes]
    monkeypatch.setattr(closed_loop, "generate_urban_scenes", lambda: {"soma-construction-zone": None})
    path = tmp_path / "scenes.json.gz"
    closed_loop.export_driven_scenes(path)
    monkeypatch.setenv(closed_loop.SCENE_CACHE_ENV, str(path))
    try:
        for cache in caches:
            cache.cache_clear()
        prebuilt = closed_loop.load_driven_scene("soma-construction-zone")
        assert prebuilt.frames == original.frames
        assert prebuilt.states == original.states
        assert closed_loop.load_playback("soma-construction-zone") == playback
    finally:
        monkeypatch.undo()
        for cache in caches:
            cache.cache_clear()


def test_api_imports_without_scipy_or_torch() -> None:
    code = "import sys, wayframe.api.app; sys.exit(any(m in sys.modules for m in ('scipy', 'torch')))"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_a_failed_save_does_not_break_the_replan() -> None:
    class ThrottledTable:
        def put_item(self, Item: dict) -> None:  # noqa: N803
            assert Item["expires_at"] > Item["created_at"]
            raise ClientError({"Error": {"Code": "ProvisionedThroughputExceededException"}}, "PutItem")

    store = TelemetryStore()
    store._table = ThrottledTable()
    assert store.save_replay({"scene_id": "x"})["scene_id"] == "x"


@pytest.mark.parametrize("limit", [0, -5, 100000])
def test_replay_limit_is_bounded(limit: int) -> None:
    assert TestClient(app).get(f"/api/replays?limit={limit}").status_code == 422
