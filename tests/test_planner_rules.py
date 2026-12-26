"""The planner must stay on the road, give way to people, and not speed."""

from __future__ import annotations

import numpy as np

from wayframe.planner.frenet import plan_ego_trajectory
from wayframe.planner.rules import RoadModel, fails_to_yield
from wayframe.schema import AgentClass, HDMap, LanePolyline, OrientedBox3D

EGO = OrientedBox3D(x=0, y=0, z=0.8, length=4.6, width=1.95, height=1.6, vx=8.0, agent_class=AgentClass.EGO)


def _lane(y: float, name: str, kind: str = "driving", reverse: bool = False, limit: float = 13.0) -> LanePolyline:
    xs = np.linspace(-40, 100, 22)[:: -1 if reverse else 1]
    return LanePolyline(
        lane_id=name, lane_type=kind, points=[(float(x), y, 0.0) for x in xs], speed_limit_mps=limit
    )


def _box(x: float, y: float, cls: AgentClass, size: tuple[float, float], vy: float = 0.0) -> OrientedBox3D:
    return OrientedBox3D(
        x=x, y=y, z=0.8, length=size[0], width=size[1], height=1.6, vy=vy, agent_class=cls, track_id="a"
    )


def test_road_model_knows_lanes_from_verges() -> None:
    road = RoadModel.from_map(
        HDMap(lanes=[_lane(0, "own"), _lane(3.6, "other", reverse=True), _lane(-3.0, "bike", "bike")]), EGO
    )
    assert road is not None
    xs = np.array([10.0, 10.0, 10.0])
    ys = np.array([0.0, 3.6, -3.0])
    assert (road.off_road_m(xs, ys, 0.98) > 0.15).tolist() == [False, False, True]
    assert road.in_oncoming(xs, ys).tolist() == [False, True, False]
    assert len(road.starts) == 2  # a straight lane collapses to one segment


def test_blocked_single_lane_stops_instead_of_leaving_the_road() -> None:
    barrier = _box(22.0, 0.0, AgentClass.BARRIER, (2.0, 1.0))
    single = HDMap(lanes=[_lane(0, "own")])
    plan, _ = plan_ego_trajectory(EGO, [], [barrier], hd_map=single)
    assert plan.is_safe
    assert plan.waypoints[-1][0] < 22.0 - 1.0 - 2.3  # short of the barrier
    road = RoadModel.from_map(single, EGO)
    xs, ys, _ = np.array(plan.waypoints).T
    assert road is not None and road.off_road_m(xs, ys, 0.98).max() <= 0.15


def test_waits_for_a_crossing_pedestrian() -> None:
    person = _box(20.0, -5.0, AgentClass.PEDESTRIAN, (0.6, 0.6), vy=1.5)
    plan, _ = plan_ego_trajectory(EGO, [], [person], hd_map=HDMap(lanes=[_lane(0, "a"), _lane(3.6, "b")]))
    xs, ys, vs = np.array(plan.waypoints).T
    path = np.array([(20.0, -5.0 + 1.5 * 0.2 * (k + 1)) for k in range(25)])
    assert plan.is_safe
    assert vs.max() <= EGO.vx
    assert not fails_to_yield(xs, ys, EGO.vx, path, 0.3, (2.3, 0.98))


def test_ignores_a_pedestrian_walking_away() -> None:
    person = _box(20.0, -6.0, AgentClass.PEDESTRIAN, (0.6, 0.6), vy=-1.5)
    plan, _ = plan_ego_trajectory(EGO, [], [person], hd_map=HDMap(lanes=[_lane(0, "a")]))
    assert plan.action == "cruise"


def test_does_not_speed() -> None:
    slow = HDMap(lanes=[_lane(0, "a", limit=8.0)])
    chasing = _box(-9.0, 0.0, AgentClass.VEHICLE, (4.5, 1.9))
    plan, _ = plan_ego_trajectory(EGO, [], [chasing], hd_map=slow)
    assert max(v for *_, v in plan.waypoints) <= 8.1
