"""Waymo-style forecasting (minADE/minFDE/MR/Brier), MOTA tracking, and safety metrics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from wayframe.forecasting.runtime import DEFAULT_ONNX_PATH, ONNXMotionForecaster
from wayframe.perception.scenes import generate_urban_scenes, scene_ground_truth
from wayframe.perception.tracker import bev_iou_oriented
from wayframe.planner.frenet import obstacle_to_box, plan_ego_trajectory
from wayframe.planner.rules import RoadModel, fails_to_yield, is_pedestrian
from wayframe.schema import CounterfactualObstacle, DrivingScene, OrientedBox3D, PlannedTrajectory

FORECAST_STEP_S = 0.2
FORECAST_STEPS = 25
MATCH_DIST_M = 2.2
EGO_HALF_M = (2.3, 0.98)
OFF_ROAD_TOLERANCE_M = 0.15


def evaluate_forecasting_metrics(onnx_path: Path = DEFAULT_ONNX_PATH) -> dict:
    """Score forecasts on the app's own four scenes over the full 5 s horizon.

    Uses the decoded forecasts the planner and the studio receive, made from tracker output, for
    every frame and every track that matches a real agent. The model never trains on these scenes.
    A constant-velocity forecast from the same tracks is scored alongside as the baseline to beat.
    """
    forecaster = ONNXMotionForecaster(onnx_path)
    steps = np.arange(1, FORECAST_STEPS + 1) * FORECAST_STEP_S
    rows: list[tuple[str, list[float]]] = []

    for scene in generate_urban_scenes().values():
        for frame in scene.frames:
            ego = frame.ego_pose
            forecasts = forecaster.forecast_scene_frame(scene, frame.frame_idx)
            future = [
                {a.track_id: (a.x - ego.x, a.y - ego.y) for a in scene_ground_truth(scene.scene_id, frame.timestamp_s + t)}
                for t in steps
            ]
            for trk, fc in zip(frame.tracked_boxes, forecasts):
                gt = min(frame.gt_boxes, key=lambda g: math.hypot(g.x - trk.x, g.y - trk.y))
                if math.hypot(gt.x - trk.x, gt.y - trk.y) > MATCH_DIST_M:
                    continue
                truth = np.array([f[gt.track_id] for f in future])
                l2 = np.array([np.linalg.norm(np.array(m.waypoints) - truth, axis=-1) for m in fc.modes])
                ade, fde = l2.mean(axis=-1), l2[:, -1]
                best = int(np.argmin(fde))
                top = int(np.argmax([m.probability for m in fc.modes]))
                cv = np.array([trk.x, trk.y]) + steps[:, None] * np.array([trk.vx, trk.vy])
                cv_l2 = np.linalg.norm(cv - truth, axis=-1)
                rows.append(
                    (
                        scene.scene_id,
                        [
                            ade.min(),
                            fde.min(),
                            float(fde.min() > 2.0),
                            fde[best] + (1.0 - fc.modes[best].probability) ** 2,
                            ade[top],
                            fde[top],
                            cv_l2.mean(),
                            cv_l2[-1],
                        ],
                    )
                )

    names = (
        "minADE_6", "minFDE_6", "miss_rate_2m", "brier_minFDE",
        "top1_ADE", "top1_FDE", "const_velocity_ADE", "const_velocity_FDE",
    )

    def summarise(vals: list[list[float]]) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in zip(names, np.mean(vals, axis=0))}

    return {
        **summarise([v for _, v in rows]),
        "horizon_s": float(steps[-1]),
        "forecasts_scored": len(rows),
        "per_scene": {
            sid: summarise([v for s, v in rows if s == sid]) for sid in generate_urban_scenes()
        },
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


def _boxes_at(
    scene_id: str, ego: OrientedBox3D, t_scene: float, t_ahead: float, injected: list[OrientedBox3D]
) -> list[OrientedBox3D]:
    """True agents (from the scene script) and injected hazards, `t_ahead` s on, in the ego frame."""
    scripted = [
        b.model_copy(update={"x": b.x - ego.x, "y": b.y - ego.y})
        for b in scene_ground_truth(scene_id, t_scene + t_ahead)
    ]
    moved = [
        b.model_copy(update={"x": b.x + b.vx * t_ahead, "y": b.y + b.vy * t_ahead}) for b in injected
    ]
    return scripted + moved


def _plan_collides(
    scene: DrivingScene, frame_idx: int, plan: PlannedTrajectory, injected: list[OrientedBox3D]
) -> bool:
    frame = scene.frames[frame_idx]
    for k, (wx, wy, _) in enumerate(plan.waypoints):
        ego_box = frame.ego_pose.model_copy(update={"x": wx, "y": wy, "yaw": 0.0})
        boxes = _boxes_at(
            scene.scene_id, frame.ego_pose, frame.timestamp_s, (k + 1) * FORECAST_STEP_S, injected
        )
        if any(bev_iou_oriented(ego_box, b) > 0.0 for b in boxes):
            return True
    return False


def _cuts_up_pedestrian(
    scene: DrivingScene, frame_idx: int, plan: PlannedTrajectory, injected: list[OrientedBox3D]
) -> bool:
    """True if the plan goes ahead of a real pedestrian it could have stopped for."""
    frame = scene.frames[frame_idx]
    ahead = [
        _boxes_at(scene.scene_id, frame.ego_pose, frame.timestamp_s, (k + 1) * FORECAST_STEP_S, injected)
        for k in range(len(plan.waypoints))
    ]
    xs, ys, _ = np.array(plan.waypoints).T
    v0 = math.hypot(frame.ego_pose.vx, frame.ego_pose.vy)
    return any(
        fails_to_yield(
            xs, ys, v0, np.array([(step[n].x, step[n].y) for step in ahead]), 0.5 * box.length, EGO_HALF_M
        )
        for n, box in enumerate(ahead[0])
        if is_pedestrian(box.agent_class)
    )


def evaluate_closed_loop_safety(onnx_path: Path = DEFAULT_ONNX_PATH) -> dict[str, float]:
    """Check planned ego paths against the agents' true future positions.

    `collision_rate` (gated) covers five fixed scenarios, three with an injected hazard.
    `stress_test_collided` (reported, not gated) is one much harder jaywalker case.
    `all_frames_collision_rate` (gated) repeats the check from every frame of every scene, leaving
    out frames where the scripted ego already overlaps an agent. `all_frames_unavoidable` counts
    the collisions where every trajectory the planner could have chosen also made contact.
    Each plan is followed for 5 s without replanning, and other agents do not react to it.
    """
    forecaster = ONNXMotionForecaster(onnx_path)
    scenes = generate_urban_scenes()

    def plan_for(
        scene: DrivingScene, idx: int, injected: list[OrientedBox3D]
    ) -> tuple[PlannedTrajectory, list[PlannedTrajectory]]:
        frame = scene.frames[idx]
        forecasts = forecaster.forecast_scene_frame(scene, idx, extra_agents=injected)
        return plan_ego_trajectory(frame.ego_pose, forecasts, list(frame.tracked_boxes) + injected, hd_map=scene.hd_map)

    scenarios = [
        ("sf-market-intersection", 14, None),
        (
            "sf-market-intersection",
            14,
            CounterfactualObstacle(obstacle_id="jw-1", kind="jaywalker", x=16.0, y=-5.0, vy=1.6),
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
    safe_count = scenario_cut_up = 0
    min_clearances = []
    for scene_id, frame_idx, obs in scenarios:
        injected = [obstacle_to_box(obs)] if obs is not None else []
        plan, _ = plan_for(scenes[scene_id], frame_idx, injected)
        safe_count += not _plan_collides(scenes[scene_id], frame_idx, plan, injected)
        scenario_cut_up += _cuts_up_pedestrian(scenes[scene_id], frame_idx, plan, injected)
        min_clearances.append(plan.min_clearance_m)

    # Reported only: the jaywalker appears closer, with a car turning across the ego lane and another
    # pedestrian crossing. Only about 2% of 3,080 sampled ego motions avoid contact, against 9% for
    # the gated jaywalker above.
    stress_scene, stress_idx = scenes["sf-market-intersection"], 14
    stress = [
        obstacle_to_box(
            CounterfactualObstacle(obstacle_id="jw-2", kind="jaywalker", x=12.0, y=-1.8, vy=1.6)
        )
    ]
    stress_plan, _ = plan_for(stress_scene, stress_idx, stress)
    stress_collided = _plan_collides(stress_scene, stress_idx, stress_plan, stress)

    checked = collided = unavoidable = off_road = cut_up = 0
    progress: list[float] = []
    for scene in scenes.values():
        for idx, frame in enumerate(scene.frames):
            here = frame.ego_pose.model_copy(update={"x": 0.0, "y": 0.0})
            now = _boxes_at(scene.scene_id, frame.ego_pose, frame.timestamp_s, 0.0, [])
            if any(bev_iou_oriented(here, b) > 0.0 for b in now):
                continue
            checked += 1
            plan, candidates = plan_for(scene, idx, [])
            xs, ys, _ = np.array(plan.waypoints).T
            road = RoadModel.from_map(scene.hd_map, frame.ego_pose)
            if road is not None:
                off_road += bool(road.off_road_m(xs, ys, EGO_HALF_M[1]).max() > OFF_ROAD_TOLERANCE_M)
            cut_up += _cuts_up_pedestrian(scene, idx, plan, [])
            progress.append(xs[-1] / max(1.0, frame.ego_pose.vx * FORECAST_STEP_S * FORECAST_STEPS))
            if _plan_collides(scene, idx, plan, []):
                collided += 1
                unavoidable += all(_plan_collides(scene, idx, c, []) for c in candidates)

    return {
        "scenarios_evaluated": len(scenarios),
        "safe_plans": safe_count,
        "collision_rate": round(1.0 - safe_count / len(scenarios), 4),
        "avg_min_clearance_m": round(float(np.mean(min_clearances)), 3),
        "stress_test_collided": stress_collided,
        "all_frames_checked": checked,
        "all_frames_collided": collided,
        "all_frames_unavoidable": unavoidable,
        "all_frames_off_road": off_road,
        "all_frames_failed_to_yield": cut_up,
        "scenarios_failed_to_yield": scenario_cut_up,
        # Distance covered as a share of holding the current speed: stops "never move" from passing
        "mean_progress": round(float(np.mean(progress)), 3),
        "all_frames_collision_rate": round(collided / checked, 4),
    }


def run_full_evaluation(onnx_path: Path = DEFAULT_ONNX_PATH) -> dict:
    return {
        "forecasting": evaluate_forecasting_metrics(onnx_path=onnx_path),
        "tracking": evaluate_tracking_mota(),
        "safety": evaluate_closed_loop_safety(onnx_path=onnx_path),
    }
