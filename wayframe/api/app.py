"""FastAPI backend + Mangum Lambda handler for Wayframe 3D AV Perception & Forecasting Studio."""

from __future__ import annotations

import json
import time
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from mangum import Mangum
from pydantic import BaseModel, Field

from wayframe.api.store import TelemetryStore
from wayframe.forecasting.runtime import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_ONNX_PATH,
    ONNXMotionForecaster,
)
from wayframe.perception.scenes import get_scene, list_scene_metadata
from wayframe.planner.frenet import obstacle_to_box, plan_ego_trajectory
from wayframe.schema import CounterfactualObstacle

app = FastAPI(
    title="Wayframe 3D AV Perception & Motion Forecasting API",
    version="0.1.0",
    description="Waymo-style 3D LiDAR perception, VectorNet/MTR ONNX forecasting, and counterfactual Frenet planning.",
)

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


class CounterfactualRequest(BaseModel):
    obstacles: list[CounterfactualObstacle] = Field(default_factory=list, max_length=12)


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
    return {"scenes": list_scene_metadata()}


@app.get("/api/scenes/{scene_id}")
def scene_detail(scene_id: str) -> dict:
    try:
        scene = get_scene(scene_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "scene_id": scene.scene_id,
        "name": scene.name,
        "description": scene.description,
        "city": scene.city,
        "dt_s": scene.dt_s,
        "num_frames": len(scene.frames),
        "hd_map": scene.hd_map.model_dump(),
    }


@app.get("/api/scenes/{scene_id}/frames/{frame_idx}")
def scene_frame(scene_id: str, frame_idx: int) -> dict:
    try:
        scene = get_scene(scene_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if frame_idx < 0 or frame_idx >= len(scene.frames):
        raise HTTPException(status_code=404, detail=f"frame_idx must be in [0, {len(scene.frames) - 1}]")

    t0 = time.perf_counter()
    frame = scene.frames[frame_idx]
    forecaster = get_forecaster()
    forecasts = forecaster.forecast_scene_frame(scene, frame_idx)
    plan, candidates = plan_ego_trajectory(
        frame.ego_pose, forecasts, frame.tracked_boxes, hd_map=scene.hd_map
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "scene_id": scene_id,
        "frame_idx": frame.frame_idx,
        "timestamp_s": frame.timestamp_s,
        "ego_pose": frame.ego_pose.model_dump(),
        "lidar_points": frame.lidar_points,
        "gt_boxes": [b.model_dump() for b in frame.gt_boxes],
        "detected_boxes": [b.model_dump() for b in frame.detected_boxes],
        "tracked_boxes": [b.model_dump() for b in frame.tracked_boxes],
        "forecasts": [fc.model_dump() for fc in forecasts],
        "plan": plan.model_dump(),
        "candidates": [c.model_dump() for c in candidates[:6]],
        "inference_ms": elapsed_ms,
    }


@app.post("/api/scenes/{scene_id}/frames/{frame_idx}/counterfactual")
def run_counterfactual(scene_id: str, frame_idx: int, req: CounterfactualRequest) -> dict:
    try:
        scene = get_scene(scene_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if frame_idx < 0 or frame_idx >= len(scene.frames):
        raise HTTPException(status_code=404, detail=f"frame_idx must be in [0, {len(scene.frames) - 1}]")

    t0 = time.perf_counter()
    frame = scene.frames[frame_idx]
    forecaster = get_forecaster()

    base_forecasts = forecaster.forecast_scene_frame(scene, frame_idx)
    base_plan, _ = plan_ego_trajectory(
        frame.ego_pose, base_forecasts, frame.tracked_boxes, hd_map=scene.hd_map
    )

    extra_boxes = [obstacle_to_box(obs) for obs in req.obstacles]
    cf_forecasts = forecaster.forecast_scene_frame(scene, frame_idx, extra_agents=extra_boxes)
    all_boxes = list(frame.tracked_boxes) + extra_boxes
    cf_plan, cf_candidates = plan_ego_trajectory(
        frame.ego_pose, cf_forecasts, all_boxes, hd_map=scene.hd_map
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    get_store().save_replay(
        {
            "scene_id": scene_id,
            "frame_idx": frame_idx,
            "num_obstacles": len(req.obstacles),
            "obstacle_kinds": [o.kind for o in req.obstacles],
            "baseline_action": base_plan.action,
            "counterfactual_action": cf_plan.action,
            "min_clearance_m": cf_plan.min_clearance_m,
            "min_ttc_s": cf_plan.min_ttc_s,
            "is_safe": cf_plan.is_safe,
            "inference_ms": elapsed_ms,
        }
    )

    return {
        "scene_id": scene_id,
        "frame_idx": frame_idx,
        "injected_boxes": [b.model_dump() for b in extra_boxes],
        "tracked_boxes": [b.model_dump() for b in all_boxes],
        "forecasts": [fc.model_dump() for fc in cf_forecasts],
        "baseline_plan": base_plan.model_dump(),
        "plan": cf_plan.model_dump(),
        "candidates": [c.model_dump() for c in cf_candidates[:6]],
        "inference_ms": elapsed_ms,
    }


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
