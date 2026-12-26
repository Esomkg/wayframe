"""Regression tests for faults that hid agents from the planner or made its paths unrealistic."""

from __future__ import annotations

import itertools
import math

import numpy as np

from wayframe.forecasting.features import extract_agent_features
from wayframe.perception.lidar import run_lidar_perception
from wayframe.perception.scenes import (
    _sample_box_lidar,
    _sample_ground_and_environment,
    generate_urban_scenes,
    scene_ground_truth,
)
from wayframe.perception.tracker import AB3DMOTTracker, bev_iou_oriented
from wayframe.planner.frenet import _path_yaws, plan_ego_trajectory
from wayframe.schema import AgentClass, OrientedBox3D


def _box(x: float, y: float, cls: AgentClass = AgentClass.VEHICLE, **kw: float) -> OrientedBox3D:
    dims = {"length": 4.5, "width": 1.9, "height": 1.5}
    if cls == AgentClass.PEDESTRIAN:
        dims = {"length": 0.65, "width": 0.65, "height": 1.75}
    return OrientedBox3D(x=x, y=y, z=0.5 * dims["height"] + 0.02, agent_class=cls, **{**dims, **kw})


def _detect(*boxes: OrientedBox3D) -> list[OrientedBox3D]:
    rng = np.random.default_rng(3)
    clouds = [_sample_box_lidar(b, rng, 95 if b.length > 2 else 32) for b in boxes]
    return run_lidar_perception(np.vstack([_sample_ground_and_environment(0, 0, rng), *clouds]))[0]


def _nearest(boxes: list[OrientedBox3D], x: float, y: float) -> float:
    return min((math.hypot(b.x - x, b.y - y) for b in boxes), default=math.inf)


def test_pedestrian_beside_the_car_is_detected() -> None:
    assert _nearest(_detect(_box(0.5, 1.7, AgentClass.PEDESTRIAN)), 0.5, 1.7) < 0.6


def test_parked_van_alongside_stays_one_object() -> None:
    found = _detect(_box(0.5, -2.8, length=5.6, width=2.15, height=2.3))
    assert len(found) == 1
    assert found[0].length > 5.0


def test_agents_close_together_are_not_dropped() -> None:
    """Two cars with a small gap once formed a blob that was discarded, hiding both."""
    found = _detect(_box(14.0, 0.0), _box(15.0, 2.8))
    assert found
    covered = [any(bev_iou_oriented(b, car) > 0.2 for b in found) for car in (_box(14.0, 0.0), _box(15.0, 2.8))]
    assert all(covered)


def test_tracker_learns_speed_fast_and_keeps_hidden_agents() -> None:
    tracker = AB3DMOTTracker(dt=0.1, max_age=6, min_hits=1)
    for step in range(5):
        tracks = tracker.step([_box(10.0 + 1.5 * step, 0.0)])
    assert abs(tracks[0].vx - 15.0) < 1.5
    for _ in range(4):
        tracks = tracker.step([])
    assert len(tracks) == 1
    assert abs(tracks[0].x - 22.0) < 1.0


def test_scene_agents_never_drive_through_each_other() -> None:
    for scene_id in generate_urban_scenes():
        for k in range(90):
            for a, b in itertools.combinations(scene_ground_truth(scene_id, k * 0.1), 2):
                assert bev_iou_oriented(a, b) == 0.0, (scene_id, k, a.track_id, b.track_id)


def test_stopping_car_does_not_slide_sideways() -> None:
    ego = _box(0.0, 0.0, vx=7.0)
    _, candidates = plan_ego_trajectory(ego, [], [])
    for c in candidates:
        for (x0, y0, _), (x1, y1, _) in itertools.pairwise(c.waypoints):
            assert abs(y1 - y0) <= 0.8 * (x1 - x0) + 0.02


def test_planner_brakes_for_blocked_road_and_ignores_clear_one() -> None:
    ego = _box(0.0, 0.0, vx=7.0)
    wall = [_box(14.0, y, track_id=f"w{y}") for y in (-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0)]
    plan, _ = plan_ego_trajectory(ego, [], wall)
    assert plan.is_safe
    assert plan.waypoints[-1][2] < 0.5
    clear, _ = plan_ego_trajectory(ego, [], [])
    assert clear.action == "cruise"


def test_footprint_turns_with_the_predicted_path() -> None:
    path = np.array([[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [2.0, 1.01]])
    assert np.allclose(_path_yaws(path, (0.0, 0.0), 0.0), [0.0, 0.0, math.pi / 2, math.pi / 2])


def test_scene_agents_move_believably() -> None:
    """Agents must travel the way they face, and never change velocity in a single jump."""
    for scene_id in generate_urban_scenes():
        frames = [scene_ground_truth(scene_id, k * 0.1) for k in range(90)]
        for path in zip(*frames):
            vel = [((b.x - a.x) / 0.1, (b.y - a.y) / 0.1) for a, b in itertools.pairwise(path)]
            for (vx, vy), box in zip(vel, path):
                if math.hypot(vx, vy) > 0.5:
                    off = (math.atan2(vy, vx) - box.yaw + math.pi) % (2 * math.pi) - math.pi
                    assert abs(off) < math.radians(12), (scene_id, box.track_id)
            for (ax, ay), (bx, by) in itertools.pairwise(vel):
                assert math.hypot(bx - ax, by - ay) < 2.0, (scene_id, path[0].track_id)


def test_turn_lanes_reach_the_forecaster() -> None:
    scene = generate_urban_scenes()["sf-market-intersection"]
    car = _box(21.0, 5.4, vx=-6.0, track_id="car")
    _, _, lanes = extract_agent_features(car, [car], [car], scene.hd_map)
    assert lanes[..., 4].any()
    assert not lanes[..., 4].all()
