"""FastAPI backend + Mangum Lambda handler for Wayframe 3D AV Perception & Forecasting Studio."""

from __future__ import annotations

import json
import time
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from mangum import Mangum
from pydantic import BaseModel, Field

from wayframe.api.store import TelemetryStore
from wayframe.forecasting.runtime import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_ONNX_PATH,
    ONNXMotionForecaster,
)
from wayframe.planner.closed_loop import (
    DRIVE_FRAMES,
    DrivenScene,
    PlacedObstacle,
    available_scenes,
    load_driven_scene,
    load_playback,
    simulate_obstacles,
)
from wayframe.schema import DrivingScene

app = FastAPI(
    title="Wayframe 3D AV Perception & Motion Forecasting API",
    version="0.1.0",
    description="Waymo-style 3D LiDAR perception, VectorNet/MTR ONNX forecasting, and counterfactual Frenet planning.",
)

app.add_middleware(GZipMiddleware, minimum_size=2000, compresslevel=5)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_forecaster() -> ONNXMotionForecaster:
    return ONNXMotionForecaster(DEFAULT_ONNX_PATH)


@lru_cache(maxsize=1)
def get_store() -> TelemetryStore:
    return TelemetryStore()


class SimulationRequest(BaseModel):
    obstacles: list[PlacedObstacle] = Field(min_length=1, max_length=12)


def find_scene(scene_id: str) -> DrivenScene:
    if scene_id not in available_scenes():
        raise HTTPException(status_code=404, detail=f"Unknown scene_id '{scene_id}'. See /api/scenes")
    return load_driven_scene(scene_id)


@app.get("/api/health")
def health() -> dict:
    parity_path = DEFAULT_ARTIFACT_DIR / "onnx_parity_report.json"
    parity = json.loads(parity_path.read_text()) if parity_path.exists() else {}
    return {
        "status": "ok",
        "service": "wayframe",
        "onnx_model_exists": DEFAULT_ONNX_PATH.exists(),
        "model_size_mb": parity.get("model_size_mb"),
        "p50_latency_ms_batch4": parity.get("p50_latency_ms_batch4"),
        "store_backend": get_store().backend,
    }


@app.get("/api/scenes")
def list_scenes() -> dict:
    return {"scenes": [_describe(s) for s in available_scenes().values()]}


@app.get("/api/scenes/{scene_id}")
def scene_detail(scene_id: str) -> dict:
    scene = find_scene(scene_id).scene
    return {**_describe(scene), "hd_map": scene.hd_map.model_dump()}


def _describe(scene: DrivingScene) -> dict:
    return {
        "scene_id": scene.scene_id,
        "name": scene.name,
        "description": scene.description,
        "city": scene.city,
        "dt_s": scene.dt_s,
        "num_frames": DRIVE_FRAMES,
        "num_lanes": len(scene.hd_map.lanes),
    }


@app.get("/api/scenes/{scene_id}/playback")
def scene_playback(scene_id: str) -> Response:
    """The whole scene in one reply, so the studio can play it without waiting for each frame."""
    find_scene(scene_id)
    return Response(
        load_playback(scene_id), media_type="application/json", headers={"Content-Encoding": "gzip"}
    )


@app.post("/api/scenes/{scene_id}/simulate")
def simulate(scene_id: str, req: SimulationRequest) -> dict:
    """Drop obstacles on the road and drive on from there, replanning five times a second."""
    driven = find_scene(scene_id)
    t0 = time.perf_counter()
    result = simulate_obstacles(driven, req.obstacles, get_forecaster())
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    get_store().save_replay(
        {
            "scene_id": scene_id,
            "frame_idx": result.frames[0].frame_idx,
            "num_obstacles": len(req.obstacles),
            "obstacle_kinds": [o.kind for o in req.obstacles],
            "outcome": result.outcome,
            "closest_m": result.closest_m,
            "inference_ms": elapsed_ms,
        }
    )
    return {"scene_id": scene_id, **result.model_dump(), "inference_ms": elapsed_ms}


@app.get("/api/evals")
def get_eval_reports() -> dict:
    eval_path = DEFAULT_ARTIFACT_DIR / "eval_report.json"
    parity_path = DEFAULT_ARTIFACT_DIR / "onnx_parity_report.json"
    return {
        "eval_gate": json.loads(eval_path.read_text()) if eval_path.exists() else None,
        "onnx_parity": json.loads(parity_path.read_text()) if parity_path.exists() else None,
    }


@app.get("/api/replays")
def list_replays(limit: int = Query(default=20, ge=1, le=50)) -> dict:
    return {"backend": get_store().backend, "replays": get_store().list_replays(limit=limit)}


handler = Mangum(app, lifespan="off")
