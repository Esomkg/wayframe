"""Closed-loop driving: the car follows its own plan, replanning as it goes.

Two uses:
- `drive_scene` simulates a whole scene with the car driving itself. LiDAR and tracking see the road
  from wherever the car really is. It needs SciPy, so it runs at build time.
- `simulate_obstacles` branches off a driven scene when obstacles are dropped in. The other agents
  keep their recorded motion, so it is quick enough to run on request.

Other agents never react to the car or to dropped obstacles.
"""

from __future__ import annotations

import gzip
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from wayframe.forecasting.runtime import ONNXMotionForecaster
from wayframe.perception.scenes import build_scene, generate_urban_scenes, get_scene, long_script
from wayframe.planner.frenet import (
    EgoMotion,
    EgoRollout,
    PlannerConfig,
    _HazardSet,
    obstacle_to_box,
    plan_from_motion,
)
from wayframe.schema import (
    AgentForecast,
    CounterfactualObstacle,
    DrivingScene,
    HDMap,
    OrientedBox3D,
    PlannedTrajectory,
)

DRIVE_FRAMES = 200  # 20 s
REPLAN_EVERY = 2  # frames: the planner works in 0.2 s steps and frames are 0.1 s apart
EGO_HALF_M = (2.3, 0.98)
AgentScript = Callable[[float], tuple[OrientedBox3D, list[OrientedBox3D]]]
JAYWALKER_CLEAR_M = 6.0  # how far past the car's path a jaywalker walks before stopping


# Tuned on random scenes: with the defaults, the car clings to its last choice of path and waits longer
DRIVING_CONFIG = PlannerConfig(
    change_of_mind_weight=1.5, blocked_lane_weight=10.0, boxed_in_weight=30.0, parked_margin_growth_mps=0.05,
    ego_box_turns=True, ignore_beyond_m=8.0,
)

# After waiting a while, edge past what is parked in the way: closer, slower and across the centre line
# if that is clear. The rules about people and moving traffic stay the same.
EDGE_PAST_CONFIG = replace(
    DRIVING_CONFIG, parked_margin_m=0.1, parked_margin_growth_mps=0.0, oncoming_weight=4.0, min_lane_change_m=6.0
)
PATIENCE_S = 2.0
EDGE_PAST_M = 20.0  # how far it keeps doing so after setting off


class EgoState(BaseModel):
    """The car's motion at one frame. `lane_y` is the middle of the lane it wants to be in."""

    x: float
    y: float
    speed: float
    slope: float = 0.0
    curvature: float = 0.0
    lane_y: float
    cruise_speed: float
    previous_target: float | None = None

    def pose(self, template: OrientedBox3D) -> OrientedBox3D:
        yaw = math.atan(self.slope)
        return template.model_copy(
            update={
                "x": round(self.x, 3), "y": round(self.y, 3), "yaw": round(yaw, 4),
                "vx": round(self.speed * math.cos(yaw), 3), "vy": round(self.speed * math.sin(yaw), 3),
            }
        )


class DrivenFrame(BaseModel):
    """One moment of a drive, in world coordinates.

    `forecasts` and `plan` are only set on frames where the car planned; it follows the last one until then.
    """

    frame_idx: int
    ego_pose: OrientedBox3D
    tracked_boxes: list[OrientedBox3D]
    forecasts: list[AgentForecast] | None = None
    plan: PlannedTrajectory | None = None


class DrivenScene(BaseModel):
    """A scene in which the car drove itself, with what it saw, planned and did at every frame."""

    scene: DrivingScene
    frames: list[DrivenFrame]
    states: list[EgoState]


class PlacedObstacle(CounterfactualObstacle):
    """An obstacle fixed to the road: x and y are world coordinates when it appears."""

    x: float = Field(ge=-500.0, le=1000.0)
    y: float = Field(ge=-100.0, le=100.0)
    from_frame: int = Field(ge=0, lt=DRIVE_FRAMES)


class Simulation(BaseModel):
    """What the car did about the dropped obstacles."""

    frames: list[DrivenFrame]
    outcome: str  # "hit", "stopped", "steered", "slowed" or "unaffected"
    closest_m: float  # smallest gap to a dropped obstacle
    hit_frame: int | None = None


@dataclass
class _Pilot:
    """Follows a plan between replans."""

    state: EgoState
    dt: float
    config: PlannerConfig
    _rollout: EgoRollout | None = field(default=None)
    _start: EgoState | None = field(default=None)
    _elapsed: int = 0
    _waited_s: float = 0.0
    _edge_past_to: float = -math.inf  # x

    @property
    def due(self) -> bool:
        return self._rollout is None or self._elapsed >= REPLAN_EVERY

    def plan(
        self, forecasts: list[AgentForecast], boxes: list[OrientedBox3D], hd_map: HDMap, template: OrientedBox3D
    ) -> PlannedTrajectory:
        """Make a new plan from forecasts and boxes in the car's frame."""
        s = self.state
        if self._waited_s >= PATIENCE_S:
            self._edge_past_to = s.x + EDGE_PAST_M
        config = EDGE_PAST_CONFIG if s.x < self._edge_past_to else self.config
        motion = EgoMotion(s.cruise_speed, s.y - s.lane_y, s.slope, s.curvature, s.previous_target)
        best, self._rollout = plan_from_motion(
            s.pose(template), s.speed, motion, forecasts, boxes, config=config, hd_map=hd_map, keep=1
        )
        self._start, self._elapsed = s, 0
        self.state = s.model_copy(update={"previous_target": best[0].lateral_offset_m})
        return best[0]

    def advance(self) -> None:
        """Move one frame along the current plan."""
        assert self._rollout is not None and self._start is not None
        self._elapsed += 1
        start, roll = self._start, self._rollout
        accel = (roll.vs[0] - start.speed) / (REPLAN_EVERY * self.dt)
        t = self._elapsed * self.dt
        speed = max(0.0, start.speed + accel * t)
        travelled = 0.5 * (start.speed + speed) * t
        y, slope, curvature = roll.path.at(travelled)
        self._waited_s = self._waited_s + self.dt if speed < 0.3 else 0.0
        self.state = self.state.model_copy(
            update={
                "x": float(start.x + travelled), "y": start.y + float(y), "speed": float(speed),
                "slope": float(slope), "curvature": float(curvature),
            }
        )


class _SceneDriver:
    """Plugs the pilot into the scene simulator and records what it does."""

    def __init__(self, forecaster: ONNXMotionForecaster, dt: float, config: PlannerConfig) -> None:
        self.forecaster, self.dt, self.config = forecaster, dt, config
        self.pilot: _Pilot | None = None
        self.frames: list[DrivenFrame] = []
        self.states: list[EgoState] = []

    def ego_pose(self, frame_idx: int, scripted: OrientedBox3D) -> OrientedBox3D:
        if self.pilot is None:
            start = EgoState(
                x=scripted.x, y=scripted.y, speed=scripted.vx, lane_y=scripted.y, cruise_speed=scripted.vx
            )
            self.pilot = _Pilot(start, self.dt, self.config)
        return self.pilot.state.pose(scripted)

    def observe(self, scene: DrivingScene, frame_idx: int) -> None:
        assert self.pilot is not None
        seen = scene.frames[frame_idx]
        self.states.append(self.pilot.state)
        forecasts, plan = None, None
        if self.pilot.due:
            road = map_near(scene.hd_map, seen.ego_pose.x)
            forecasts = self.forecaster.forecast_scene_frame(scene, frame_idx, hd_map=road)
            plan = self.pilot.plan(forecasts, seen.tracked_boxes, road, seen.ego_pose)
        self.frames.append(_world_frame(frame_idx, seen.ego_pose, seen.ego_pose, seen.tracked_boxes, forecasts, plan))
        self.pilot.advance()


def _world_frame(
    frame_idx: int,
    ego: OrientedBox3D,
    seen_from: OrientedBox3D,
    boxes: list[OrientedBox3D],
    forecasts: list[AgentForecast] | None,
    plan: PlannedTrajectory | None,
) -> DrivenFrame:
    """Build a frame from boxes and forecasts relative to `seen_from` and a plan relative to `ego`."""
    if plan is not None:
        moved = [(round(x + ego.x, 2), round(y + ego.y, 2), v) for x, y, v in plan.waypoints]
        plan = plan.model_copy(update={"waypoints": moved})
    return DrivenFrame(
        frame_idx=frame_idx,
        ego_pose=ego,
        tracked_boxes=[_shift_box(b, seen_from.x, seen_from.y) for b in boxes],
        forecasts=None if forecasts is None else [_shift_forecast(f, seen_from.x, seen_from.y) for f in forecasts],
        plan=plan,
    )


def extend_map(hd_map: HDMap, extra_m: float = 320.0, spacing_m: float = 5.0) -> HDMap:
    """Continue lanes that run off the far edge of the map.

    The maps were drawn for a 4 s clip. Without this, a longer drive reaches the edge and the planner
    brakes for the end of the road.
    """
    edge = max(p[0] for lane in hd_map.lanes for p in lane.points)
    lanes = []
    for lane in hd_map.lanes:
        pts = [tuple(p) for p in lane.points]
        far_last = pts[-1][0] >= pts[0][0]
        end, before = (pts[-1], pts[-2]) if far_last else (pts[0], pts[1])
        run = end[0] - before[0]
        if end[0] >= edge - 5.0 and run > 0.0 and abs(end[1] - before[1]) < 0.05 * run:
            extra = [(end[0] + d, end[1], end[2]) for d in np.arange(spacing_m, extra_m + 1e-6, spacing_m)]
            pts = [*pts, *extra] if far_last else [*reversed(extra), *pts]
        lanes.append(lane.model_copy(update={"points": pts}))
    return hd_map.model_copy(update={"lanes": lanes})


def map_near(hd_map: HDMap, x: float, behind_m: float = 40.0, ahead_m: float = 100.0) -> HDMap:
    """The part of the map around the car, about as much road as the forecaster was trained with."""
    lanes = []
    for lane in hd_map.lanes:
        pts = [p for p in lane.points if x - behind_m <= p[0] <= x + ahead_m]
        if len(pts) >= 2:
            lanes.append(lane.model_copy(update={"points": pts}))
    return hd_map.model_copy(update={"lanes": lanes})


def drive_scene(scene_id: str, forecaster: ONNXMotionForecaster, n_frames: int = DRIVE_FRAMES) -> DrivenScene:
    """Simulate a named scene with the car driving itself."""
    return drive(get_scene(scene_id), lambda t: long_script(scene_id, t), forecaster, n_frames)


def drive(
    base: DrivingScene,
    agent_fn: AgentScript,
    forecaster: ONNXMotionForecaster,
    n_frames: int = DRIVE_FRAMES,
    config: PlannerConfig | None = None,
) -> DrivenScene:
    """Simulate a scene's script with the car driving itself. `base` supplies the map and names."""
    driver = _SceneDriver(forecaster, base.dt_s, config or DRIVING_CONFIG)
    scene = build_scene(
        scene_id=base.scene_id, name=base.name, description=base.description, city=base.city,
        hd_map=extend_map(base.hd_map), agent_fn=agent_fn, n_frames=n_frames, dt_s=base.dt_s, driver=driver,
    )
    return DrivenScene(scene=scene, frames=driver.frames, states=driver.states)


def obstacle_at(obstacle: PlacedObstacle, frame_idx: int, dt: float, path_y: float) -> OrientedBox3D:
    """World-frame box of a dropped obstacle at a frame.

    `path_y` is the line the car was on when it was dropped. A jaywalker crosses that line and stops on
    the far side. A cut-in moves over onto it, then drives straight on.
    """
    box = obstacle_to_box(obstacle)
    t = (frame_idx - obstacle.from_frame) * dt
    # Head for the car's path from whichever side it was dropped on
    side = 1.0 if obstacle.y <= path_y + 0.3 else -1.0
    if obstacle.kind == "jaywalker":
        target = path_y + side * JAYWALKER_CLEAR_M
    elif obstacle.kind == "cut_in":
        target = path_y
    else:
        target = obstacle.y
    rate = abs(box.vy)
    reach_t = abs(target - obstacle.y) / rate if rate > 1e-6 else 0.0
    moving = t < reach_t
    vy = math.copysign(rate, target - obstacle.y) if moving else 0.0
    y = obstacle.y + math.copysign(rate, target - obstacle.y) * min(t, reach_t) if rate > 1e-6 else obstacle.y
    speed = math.hypot(box.vx, vy)
    yaw = math.atan2(vy, box.vx) if speed > 0.2 else box.yaw
    return box.model_copy(
        update={"x": round(obstacle.x + box.vx * t, 3), "y": round(y, 3), "vy": vy, "yaw": round(yaw, 4)}
    )


def gap_to_ego(ego: OrientedBox3D, others: list[OrientedBox3D]) -> float:
    """Smallest gap between the car and any box, all in world coordinates. 0 or less is contact."""
    if not others:
        return math.inf
    c, s = math.cos(ego.yaw), math.sin(ego.yaw)
    rel = np.array([[b.x - ego.x, b.y - ego.y] for b in others])
    pos = np.column_stack([rel[:, 0] * c + rel[:, 1] * s, -rel[:, 0] * s + rel[:, 1] * c])
    yaw = np.array([[b.yaw - ego.yaw] for b in others])
    boxes = _HazardSet(
        weights=np.ones(len(others)),
        half_sizes=np.array([[0.5 * b.length, 0.5 * b.width] for b in others]),
        positions=pos[:, None, :], cos=np.cos(yaw), sin=np.sin(yaw),
        pedestrian=np.zeros(len(others), dtype=bool),
    )
    return float(boxes.clearance(np.zeros(1), np.zeros(1), EGO_HALF_M).min())


def _shift_box(box: OrientedBox3D, dx: float, dy: float) -> OrientedBox3D:
    return box.model_copy(update={"x": round(box.x + dx, 3), "y": round(box.y + dy, 3)})


def _shift_forecast(fc: AgentForecast, dx: float, dy: float) -> AgentForecast:
    paths = np.round(np.array([m.waypoints for m in fc.modes]) + (dx, dy), 2).tolist()
    modes = [m.model_copy(update={"waypoints": [(x, y) for x, y in p]}) for m, p in zip(fc.modes, paths)]
    return fc.model_copy(update={"modes": modes})


def simulate_obstacles(
    driven: DrivenScene, obstacles: list[PlacedObstacle], forecaster: ONNXMotionForecaster
) -> Simulation:
    """Drive the scene again from the moment the first obstacle appears."""
    scene, dt = driven.scene, driven.scene.dt_s
    first = min(o.from_frame for o in obstacles)
    pilot = _Pilot(driven.states[first], dt, DRIVING_CONFIG)
    path_y: dict[int, float] = {}  # the car's y when each obstacle appeared
    frames: list[DrivenFrame] = []
    closest, hit_frame = math.inf, None

    for f in range(first, len(scene.frames)):
        # Recorded boxes are relative to where the car drove without the obstacles
        seen = scene.frames[f]
        rx, ry = seen.ego_pose.x, seen.ego_pose.y
        ego = pilot.state.pose(seen.ego_pose)
        present = [
            obstacle_at(o, f, dt, path_y.setdefault(i, ego.y))
            for i, o in enumerate(obstacles)
            if f >= o.from_frame
        ]
        extra = [_shift_box(b, -rx, -ry) for b in present]
        boxes = [*seen.tracked_boxes, *extra]

        gap = gap_to_ego(ego, present)
        closest = min(closest, gap)
        forecasts, plan = None, None
        if pilot.due and hit_frame is None:
            road = map_near(scene.hd_map, ego.x)
            forecasts = forecaster.forecast_scene_frame(scene, f, extra_agents=extra, hd_map=road)
            dx, dy = rx - ego.x, ry - ego.y
            plan = pilot.plan(
                [_shift_forecast(fc, dx, dy) for fc in forecasts],
                [_shift_box(b, dx, dy) for b in boxes],
                road,
                seen.ego_pose,
            )
        frames.append(_world_frame(f, ego, seen.ego_pose, boxes, forecasts, plan))
        if gap <= 0.0 and hit_frame is None:
            hit_frame = f  # the car stays where it hit
            pilot.state = pilot.state.model_copy(update={"speed": 0.0})
        if hit_frame is None:
            pilot.advance()

    return Simulation(
        frames=frames,
        outcome=_outcome(driven, frames, hit_frame, present),
        closest_m=round(max(closest, 0.0), 2) if math.isfinite(closest) else 99.0,
        hit_frame=hit_frame,
    )


def _outcome(
    driven: DrivenScene, frames: list[DrivenFrame], hit_frame: int | None, final: list[OrientedBox3D]
) -> str:
    """Compare the drive with how it went without the obstacles. `final` is where they ended up."""
    if hit_frame is not None:
        return "hit"
    egos = [f.ego_pose for f in frames]
    end = egos[-1]
    waiting = max(e.vx for e in egos[-8:]) < 0.5
    if waiting and any(b.x > end.x and abs(b.y - end.y) < 2.5 for b in final):
        return "stopped"
    # Same place on the road, not same time: the car also changes lane where nothing was dropped
    without = [f.ego_pose for f in driven.frames]
    usual_y = np.interp([e.x for e in egos], [w.x for w in without], [w.y for w in without])
    if max(abs(e.y - y) for e, y in zip(egos, usual_y)) > 0.6:
        return "steered"
    if max(without[f.frame_idx].vx - f.ego_pose.vx for f in frames) > 0.8:
        return "slowed"
    return "unaffected"


SCENE_CACHE_ENV = "WAYFRAME_SCENE_CACHE"  # prebuilt scenes, for servers that should not run perception


def playback_json(driven: DrivenScene) -> bytes:
    """Everything the studio needs to play a scene, gzipped.

    LiDAR is sent as whole numbers to keep it small: world x, y, z in cm, intensity in %, class.
    """
    frames = []
    for frame, seen in zip(driven.frames, driven.scene.frames):
        pts = np.asarray(seen.lidar_points, dtype=np.float64).reshape(-1, 5)
        pts[:, 0] += seen.ego_pose.x
        pts[:, 1] += seen.ego_pose.y
        pts[:, :4] *= 100.0
        frames.append({**frame.model_dump(mode="json"), "lidar": np.rint(pts).astype(int).ravel().tolist()})
    body = {"scene_id": driven.scene.scene_id, "lane_y": driven.states[0].lane_y, "frames": frames}
    return gzip.compress(json.dumps(body, separators=(",", ":")).encode(), mtime=0)


def export_driven_scenes(path: str | Path) -> None:
    """Drive every scene and write what the API serves: `path`, and a playback file per scene beside it."""
    path = Path(path)
    kept = []
    for scene_id in generate_urban_scenes():
        driven = drive_scene(scene_id, ONNXMotionForecaster())
        _playback_file(path, scene_id).write_bytes(playback_json(driven))
        bare = [
            f.model_copy(update={"lidar_points": [], "gt_boxes": [], "detected_boxes": []})
            for f in driven.scene.frames
        ]
        scene = driven.scene.model_copy(update={"frames": bare})
        kept.append(driven.model_copy(update={"scene": scene}).model_dump(mode="json"))
    path.write_bytes(gzip.compress(json.dumps(kept, separators=(",", ":")).encode(), mtime=0))


def _playback_file(cache: str | Path, scene_id: str) -> Path:
    return Path(cache).with_name(f"playback-{scene_id}.json.gz")


@lru_cache(maxsize=1)
def _prebuilt_scenes(cache: str) -> dict[str, DrivenScene]:
    loaded = [DrivenScene.model_validate(d) for d in json.loads(gzip.decompress(Path(cache).read_bytes()))]
    return {d.scene.scene_id: d for d in loaded}


@lru_cache(maxsize=8)
def load_driven_scene(scene_id: str) -> DrivenScene:
    """A driven scene from the prebuilt file if there is one, otherwise simulated now (a few seconds)."""
    cache = os.getenv(SCENE_CACHE_ENV)
    if not cache:
        return drive_scene(scene_id, ONNXMotionForecaster())
    scenes = _prebuilt_scenes(cache)
    if scene_id not in scenes:
        raise KeyError(f"Unknown scene_id '{scene_id}'. Available: {list(scenes)}")
    return scenes[scene_id]


@lru_cache(maxsize=8)
def load_playback(scene_id: str) -> bytes:
    """Gzipped playback of a scene."""
    driven = load_driven_scene(scene_id)
    cache = os.getenv(SCENE_CACHE_ENV)
    return _playback_file(cache, scene_id).read_bytes() if cache else playback_json(driven)


def available_scenes() -> dict[str, DrivingScene]:
    """Every scene by id, for its name and map. Without a prebuilt file, nothing is driven yet."""
    cache = os.getenv(SCENE_CACHE_ENV)
    return {k: d.scene for k, d in _prebuilt_scenes(cache).items()} if cache else generate_urban_scenes()
