"""Waymo-style forecasting (minADE/minFDE/MR/Brier), MOTA tracking, and safety metrics."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from wayframe.forecasting.runtime import ONNXMotionForecaster
from wayframe.forecasting.train import DEFAULT_ONNX_PATH, build_training_dataset
from wayframe.perception.scenes import generate_urban_scenes
from wayframe.perception.tracker import bev_iou_oriented
from wayframe.planner.frenet import obstacle_to_box, plan_ego_trajectory
from wayframe.schema import CounterfactualObstacle


def evaluate_forecasting_metrics(
    onnx_path: Path = DEFAULT_ONNX_PATH, n_eval: int = 400, seed: int = 999
) -> dict[str, float]:
    """Compute Waymo Motion Forecasting metrics (minADE@6, minFDE@6, MR@2m, Brier-minFDE)."""
    hists, nbs, maps, futures = build_training_dataset(n_samples=n_eval, seed=seed)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    t0 = time.perf_counter()
    logits, trajs, _ = sess.run(
        None,
        {"agent_hist": hists, "neighbors": nbs, "map_polylines": maps},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Softmax probabilities
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.sum(probs, axis=-1, keepdims=True)

    # L2 errors: (N, K, T)
    l2 = np.linalg.norm(trajs - futures[:, None, :, :], axis=-1)
    ade_k = l2.mean(axis=-1)  # (N, K)
    fde_k = l2[:, :, -1]  # (N, K)

    best_idx = np.argmin(fde_k, axis=-1)
    row_idx = np.arange(n_eval)
    min_ade = float(ade_k[row_idx, best_idx].mean())
    min_fde = float(fde_k[row_idx, best_idx].mean())
    miss_rate = float((fde_k[row_idx, best_idx] > 2.0).mean())
    best_probs = probs[row_idx, best_idx]
    brier_min_fde = float((fde_k[row_idx, best_idx] + (1.0 - best_probs) ** 2).mean())

    return {
        "minADE_6": round(min_ade, 4),
        "minFDE_6": round(min_fde, 4),
        "miss_rate_2m": round(miss_rate, 4),
        "brier_minFDE": round(brier_min_fde, 4),
        "batch_eval_ms_per_agent": round(elapsed_ms / n_eval, 4),
    }


def evaluate_tracking_mota() -> dict[str, float]:
    """Evaluate 3D AB3DMOT tracker accuracy (MOTA & recall) across all 4 urban driving scenes."""
    scenes = generate_urban_scenes()
    total_gt = 0
    total_fn = 0
    total_fp = 0
    id_switches = 0

    for scene in scenes.values():
        prev_gt_to_trk: dict[str, str] = {}
        for frame in scene.frames[1:]:  # skip frame 0 warm-up
            gt_boxes = frame.gt_boxes
            trk_boxes = frame.tracked_boxes
            total_gt += len(gt_boxes)
            matched_trk: set[int] = set()
            curr_map: dict[str, str] = {}

            for gt in gt_boxes:
                best_j = -1
                best_score = -1.0
                for j, trk in enumerate(trk_boxes):
                    if j in matched_trk:
                        continue
                    dist = math.hypot(gt.x - trk.x, gt.y - trk.y)
                    if dist < 2.2:
                        score = bev_iou_oriented(gt, trk) + max(0.0, 1.0 - dist / 2.2)
                        if score > best_score:
                            best_score = score
                            best_j = j
                if best_j >= 0:
                    matched_trk.add(best_j)
                    tid = trk_boxes[best_j].track_id or ""
                    gid = gt.track_id or ""
                    curr_map[gid] = tid
                    if gid in prev_gt_to_trk and prev_gt_to_trk[gid] != tid:
                        id_switches += 1
                else:
                    total_fn += 1

            total_fp += max(0, len(trk_boxes) - len(matched_trk))
            prev_gt_to_trk.update(curr_map)

    mota = 1.0 - (total_fn + total_fp + id_switches) / max(total_gt, 1)
    recall = 1.0 - total_fn / max(total_gt, 1)
    return {
        "mota": round(float(mota), 4),
        "recall": round(float(recall), 4),
        "id_switches": int(id_switches),
        "total_gt_objects": int(total_gt),
    }


def evaluate_closed_loop_safety(onnx_path: Path = DEFAULT_ONNX_PATH) -> dict[str, float]:
    """Run baseline + counterfactual hazard injection scenarios and measure collision rate."""
    forecaster = ONNXMotionForecaster(onnx_path)
    scenes = generate_urban_scenes()

    scenarios = [
        ("sf-market-intersection", 14, None),
        (
            "sf-market-intersection",
            14,
            CounterfactualObstacle(obstacle_id="jw-1", kind="jaywalker", x=12.0, y=-1.8, vy=1.6),
        ),
        (
            "bay-bridge-merge",
            16,
            CounterfactualObstacle(obstacle_id="st-1", kind="stalled_vehicle", x=18.0, y=0.0),
        ),
        (
            "mission-crosswalk",
            12,
            CounterfactualObstacle(obstacle_id="ci-1", kind="cut_in", x=14.0, y=2.5, vx=6.0, vy=-1.6),
        ),
        ("soma-construction-zone", 15, None),
    ]

    safe_count = 0
    min_clearances = []
    for scene_id, frame_idx, obs in scenarios:
        scene = scenes[scene_id]
        extra = [obstacle_to_box(obs)] if obs is not None else []
        forecasts = forecaster.forecast_scene_frame(scene, frame_idx, extra_agents=extra)
        boxes = list(scene.frames[frame_idx].tracked_boxes) + extra
        ego0 = scene.frames[frame_idx].ego_pose
        plan, _ = plan_ego_trajectory(ego0, forecasts, boxes)

        # Independently roll out planned ego waypoints against future ground-truth boxes + injected obstacles
        collided = False
        dt_plan = 0.2
        for k, (wx, wy, _) in enumerate(plan.waypoints):
            t_fut = (k + 1) * dt_plan
            ego_box = ego0.model_copy(update={"x": wx, "y": wy, "yaw": 0.0})
            fut_frame_idx = frame_idx + int(round(t_fut / scene.dt_s))
            gt_obstacles = []
            if fut_frame_idx < len(scene.frames):
                fut_frame = scene.frames[fut_frame_idx]
                ego_dx = fut_frame.ego_pose.x - ego0.x
                ego_dy = fut_frame.ego_pose.y - ego0.y
                for gb in fut_frame.gt_boxes:
                    gt_obstacles.append(
                        gb.model_copy(update={"x": gb.x + ego_dx, "y": gb.y + ego_dy})
                    )
            else:
                last_idx = len(scene.frames) - 1
                last_frame = scene.frames[last_idx]
                ego_dx = last_frame.ego_pose.x - ego0.x
                ego_dy = last_frame.ego_pose.y - ego0.y
                dt_extra = max(0.0, t_fut - (last_idx - frame_idx) * scene.dt_s)
                for gb in last_frame.gt_boxes:
                    gt_obstacles.append(
                        gb.model_copy(
                            update={
                                "x": gb.x + ego_dx + gb.vx * dt_extra,
                                "y": gb.y + ego_dy + gb.vy * dt_extra,
                            }
                        )
                    )
            for ex in extra:
                gt_obstacles.append(
                    ex.model_copy(update={"x": ex.x + ex.vx * t_fut, "y": ex.y + ex.vy * t_fut})
                )
            for ob in gt_obstacles:
                if bev_iou_oriented(ego_box, ob) > 0.0:
                    collided = True
                    break
            if collided:
                break

        if not collided:
            safe_count += 1
        min_clearances.append(plan.min_clearance_m)

    collision_rate = 1.0 - safe_count / len(scenarios)
    return {
        "scenarios_evaluated": len(scenarios),
        "safe_plans": safe_count,
        "collision_rate": round(float(collision_rate), 4),
        "avg_min_clearance_m": round(float(np.mean(min_clearances)), 3),
    }


def run_full_evaluation(onnx_path: Path = DEFAULT_ONNX_PATH) -> dict:
    return {
        "forecasting": evaluate_forecasting_metrics(onnx_path=onnx_path),
        "tracking": evaluate_tracking_mota(),
        "safety": evaluate_closed_loop_safety(onnx_path=onnx_path),
    }
