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
from wayframe.perception import scenes


def test_prebuilt_scenes_match_generated_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = scenes.generate_urban_scenes()
    path = tmp_path / "scenes.json.gz"
    scenes.export_scenes(path)
    monkeypatch.setenv(scenes.SCENE_CACHE_ENV, str(path))
    try:
        scenes.generate_urban_scenes.cache_clear()
        assert scenes.generate_urban_scenes() == original
    finally:
        monkeypatch.undo()
        scenes.generate_urban_scenes.cache_clear()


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
