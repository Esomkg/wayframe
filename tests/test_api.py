"""Tests for M4: FastAPI/Mangum inference & counterfactual replay endpoints."""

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


def test_scene_frame_and_counterfactual_replay() -> None:
    rf = client.get("/api/scenes/sf-market-intersection/frames/12")
    assert rf.status_code == 200
    frame_data = rf.json()
    assert len(frame_data["lidar_points"]) > 1000
    assert len(frame_data["forecasts"]) == len(frame_data["tracked_boxes"])
    assert len(frame_data["forecasts"]) >= 2
    assert "plan" in frame_data

    rcf = client.post(
        "/api/scenes/sf-market-intersection/frames/12/counterfactual",
        json={
            "obstacles": [
                {"obstacle_id": "jw-99", "kind": "jaywalker", "x": 11.0, "y": -0.6, "vy": 1.5}
            ]
        },
    )
    assert rcf.status_code == 200
    cf_data = rcf.json()
    assert len(cf_data["injected_boxes"]) == 1
    assert "baseline_plan" in cf_data
    assert "plan" in cf_data

    rr = client.get("/api/replays")
    assert rr.status_code == 200
    assert len(rr.json()["replays"]) >= 1


def test_counterfactual_rejects_excessive_obstacles() -> None:
    too_many = [
        {"obstacle_id": f"o-{i}", "kind": "construction_cone", "x": 10.0 + i, "y": 0.0}
        for i in range(13)
    ]
    r = client.post(
        "/api/scenes/sf-market-intersection/frames/12/counterfactual",
        json={"obstacles": too_many},
    )
    assert r.status_code == 422


def test_evals_endpoint() -> None:
    re = client.get("/api/evals")
    assert re.status_code == 200
    data = re.json()
    assert data["eval_gate"]["passed"] is True
    assert data["onnx_parity"]["parity_passed"] is True
