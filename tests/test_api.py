"""Tests for M4: FastAPI/Mangum playback & obstacle simulation endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from wayframe.api.app import app

client = TestClient(app)


def test_health_and_scenes_list() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["onnx_model_exists"] is True

    rs = client.get("/api/scenes")
    assert rs.status_code == 200
    assert len(rs.json()["scenes"]) == 4


def test_playback_and_simulation() -> None:
    detail = client.get("/api/scenes/sf-market-intersection").json()
    playback = client.get("/api/scenes/sf-market-intersection/playback")
    assert playback.status_code == 200
    frames = playback.json()["frames"]
    assert len(frames) == detail["num_frames"]
    assert all(len(f["lidar"]) > 5000 and len(f["lidar"]) % 5 == 0 for f in frames)
    assert frames[0]["plan"] and frames[0]["forecasts"]
    # Coordinates are fixed to the road, so the plan starts near the car wherever it has got to
    last = [f for f in frames if f["plan"]][-1]
    assert abs(last["plan"]["waypoints"][0][0] - last["ego_pose"]["x"]) < 5.0

    ego = frames[12]["ego_pose"]
    drop = {"obstacle_id": "s-1", "kind": "stalled_vehicle", "x": ego["x"] + 25, "y": ego["y"], "from_frame": 12}
    r = client.post("/api/scenes/sf-market-intersection/simulate", json={"obstacles": [drop]})
    assert r.status_code == 200
    body = r.json()
    assert body["frames"][0]["frame_idx"] == 12
    assert body["frames"][-1]["frame_idx"] == detail["num_frames"] - 1
    assert body["outcome"] != "hit"
    assert client.get("/api/replays").json()["replays"][0]["outcome"] == body["outcome"]


def test_bad_simulation_requests_are_rejected() -> None:
    cone = {"obstacle_id": "o", "kind": "construction_cone", "x": 10.0, "y": 0.0, "from_frame": 0}
    url = "/api/scenes/sf-market-intersection/simulate"
    assert client.post(url, json={"obstacles": []}).status_code == 422
    assert client.post(url, json={"obstacles": [cone] * 13}).status_code == 422
    assert client.post(url, json={"obstacles": [{**cone, "from_frame": 200}]}).status_code == 422
    assert client.post("/api/scenes/nowhere/simulate", json={"obstacles": [cone]}).status_code == 404
    assert client.get("/api/scenes/nowhere/playback").status_code == 404


def test_evals_endpoint() -> None:
    re = client.get("/api/evals")
    assert re.status_code == 200
    data = re.json()
    assert data["eval_gate"]["passed"] is True
    assert data["onnx_parity"]["parity_passed"] is True
