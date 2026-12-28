"""Tests for the car driving itself: it follows its plan and deals with obstacles left on the road."""

from __future__ import annotations

import pytest

from wayframe.forecasting.runtime import ONNXMotionForecaster
from wayframe.perception.scenes import generate_urban_scenes, get_scene, long_script
from wayframe.planner.closed_loop import (
    DRIVE_FRAMES,
    PlacedObstacle,
    Simulation,
    extend_map,
    gap_to_ego,
    load_driven_scene,
    map_near,
    simulate_obstacles,
)

SCENES = list(generate_urban_scenes())
BAY = "bay-bridge-merge"


def drop(scene_id: str, kind: str, ahead_m: float, side_m: float = 0.0, frame: int = 0) -> Simulation:
    ego = load_driven_scene(scene_id).frames[frame].ego_pose
    placed = PlacedObstacle(
        obstacle_id="t", kind=kind, x=ego.x + ahead_m, y=ego.y + side_m, from_frame=frame
    )
    return simulate_obstacles(load_driven_scene(scene_id), [placed], ONNXMotionForecaster())


@pytest.mark.parametrize("scene_id", SCENES)
def test_car_drives_each_scene_without_contact(scene_id: str) -> None:
    driven = load_driven_scene(scene_id)
    assert len(driven.frames) == DRIVE_FRAMES
    for f in driven.frames:
        truth = long_script(scene_id, f.frame_idx * driven.scene.dt_s)[1]
        assert gap_to_ego(f.ego_pose, truth) > 0.4, f"frame {f.frame_idx}"
    moves = [b.ego_pose.x - a.ego_pose.x for a, b in zip(driven.frames, driven.frames[1:])]
    assert min(moves) >= 0.0
    # Waiting for people and traffic is fine, but it must not wait for ever
    assert driven.frames[-1].ego_pose.x > 50.0
    assert driven.frames[-1].ego_pose.vx > 0.7 * driven.frames[0].ego_pose.vx


def test_forecaster_sees_only_the_road_nearby() -> None:
    road = extend_map(get_scene(BAY).hd_map)
    xs = [p[0] for lane in map_near(road, 200.0).lanes for p in lane.points]
    assert min(xs) >= 160.0
    assert max(xs) > 290.0


def test_car_gets_past_the_roadworks() -> None:
    frames = load_driven_scene("soma-construction-zone").frames
    barriers = [b.x for b in long_script("soma-construction-zone", 0.0)[1] if b.agent_class == "barrier"]
    assert frames[-1].ego_pose.x > max(barriers)


@pytest.mark.parametrize("scene_id", SCENES)
@pytest.mark.parametrize("kind", ["stalled_vehicle", "construction_cone", "jaywalker", "cut_in"])
def test_car_avoids_an_obstacle_dropped_with_room_to_react(scene_id: str, kind: str) -> None:
    speed = load_driven_scene(scene_id).frames[0].ego_pose.vx
    # The same places as the studio's Quick Drop
    ahead, side = (6 + 0.5 * speed, 3.2) if kind == "cut_in" else (10 + 1.6 * speed, 0.0)
    result = drop(scene_id, kind, ahead, -3.0 if kind == "jaywalker" else side)
    assert result.outcome != "hit"
    assert result.closest_m > 0.3


def test_a_dropped_car_stays_put_and_the_car_steers_around_it() -> None:
    result = drop(BAY, "stalled_vehicle", 33.0)
    where = {
        (b.x, b.y) for f in result.frames for b in f.tracked_boxes if (b.track_id or "").startswith("cf-")
    }
    assert len(where) == 1
    assert result.outcome == "steered"
    assert result.frames[-1].ego_pose.x > where.pop()[0]
    assert max(f.ego_pose.y for f in result.frames) - result.frames[0].ego_pose.y > 2.0


def test_car_waits_for_a_gap_then_goes_round() -> None:
    # Dropped where the car first has to stop
    for ahead in (33.0, 37.0):
        result = drop("sf-market-intersection", "stalled_vehicle", ahead, frame=10)
        assert result.outcome == "steered", ahead


def test_car_stops_for_something_it_cannot_pass() -> None:
    ego = load_driven_scene(BAY).frames[0].ego_pose
    wall = [
        PlacedObstacle(obstacle_id=f"w{y}", kind="stalled_vehicle", x=ego.x + 45, y=ego.y + y, from_frame=0)
        for y in (-7.0, -4.7, -2.4, 0.0, 2.4, 4.7, 7.0)
    ]
    result = simulate_obstacles(load_driven_scene(BAY), wall, ONNXMotionForecaster())
    assert result.outcome == "stopped"


def test_a_hit_is_reported_and_ends_the_drive() -> None:
    result = drop(BAY, "stalled_vehicle", 8.0)
    assert result.outcome == "hit"
    assert result.hit_frame is not None
    after = [f.ego_pose.x for f in result.frames if f.frame_idx >= result.hit_frame]
    assert len(set(after)) == 1


def test_only_lanes_that_run_off_the_map_are_extended() -> None:
    before, after = get_scene(BAY).hd_map, extend_map(get_scene(BAY).hd_map)
    edge = max(p[0] for lane in before.lanes for p in lane.points)
    for old, new in zip(before.lanes, after.lanes):
        assert set(old.points) <= set(new.points)
    assert max(p[0] for lane in after.lanes for p in lane.points) > edge + 100
