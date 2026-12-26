"""Tests for M3: Counterfactual Frenet/MPC planner and Waymo-metric eval gate."""

from __future__ import annotations

from wayframe.evals.gate import check_gate
from wayframe.evals.metrics import run_full_evaluation
from wayframe.forecasting.runtime import ONNXMotionForecaster
from wayframe.perception.scenes import get_scene
from wayframe.planner.frenet import obstacle_to_box, plan_ego_trajectory
from wayframe.schema import CounterfactualObstacle


def test_counterfactual_obstacle_triggers_safe_replan() -> None:
    scene = get_scene("bay-bridge-merge")
    forecaster = ONNXMotionForecaster()
    obs = CounterfactualObstacle(
        obstacle_id="test-stalled", kind="stalled_vehicle", x=18.0, y=0.0
    )
    extra = [obstacle_to_box(obs)]
    forecasts = forecaster.forecast_scene_frame(scene, frame_idx=16, extra_agents=extra)
    boxes = list(scene.frames[16].tracked_boxes) + extra
    plan, candidates = plan_ego_trajectory(scene.frames[16].ego_pose, forecasts, boxes)
    assert len(candidates) == 108  # 9 lateral offsets x 12 speed profiles
    assert plan.is_safe is True
    assert plan.action in ("nudge_left", "nudge_right", "yield", "emergency_brake", "cruise")
    assert plan.min_clearance_m > 0.0


def test_full_evaluation_passes_ci_gate() -> None:
    report = run_full_evaluation()
    passed, failures = check_gate(report)
    assert passed, f"Eval gate failed: {failures} | report={report}"
    assert report["safety"]["collision_rate"] == 0.0
    assert report["tracking"]["mota"] >= 0.70
