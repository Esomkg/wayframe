"""Randomised driving scenes for forecaster training, run through the real perception stack.

Each sample is produced by the same LiDAR, tracker and feature code the app uses at inference, so
the model trains on realistic track noise. The four named scenes in `perception/scenes.py` are never
used here: they are held out for the evaluation gate.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wayframe.forecasting.features import agent_heading, extract_agent_features
from wayframe.perception.scenes import build_scene, collect_track_histories
from wayframe.perception.tracker import bev_iou_oriented
from wayframe.schema import AgentClass, HDMap, LanePolyline, OrientedBox3D

FUTURE_STEPS = 25
FUTURE_DT_S = 0.2
MATCH_DIST_M = 2.2
SCENE_FRAMES = 36

MotionFn = Callable[[float], tuple[float, float, float, float]]
AgentFn = Callable[[float], OrientedBox3D]
Sample = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]

_SIZES = {
    AgentClass.VEHICLE: ((4.0, 5.8), (1.75, 2.2), (1.4, 2.4)),
    AgentClass.CYCLIST: ((1.6, 2.0), (0.55, 0.8), (1.5, 1.8)),
    AgentClass.PEDESTRIAN: ((0.5, 0.8), (0.5, 0.8), (1.55, 1.9)),
    AgentClass.BARRIER: ((0.8, 2.4), (0.6, 1.0), (0.8, 1.3)),
}


def _distance_travelled(v0: float, acc: float, t: float) -> tuple[float, float]:
    """Return (distance, speed) under constant acceleration, stopping at zero speed."""
    if acc < 0.0:
        t = min(t, v0 / -acc)
    return v0 * t + 0.5 * acc * t * t, max(0.0, v0 + acc * t)


def _straight(x0: float, y0: float, heading: float, v0: float, acc: float) -> MotionFn:
    c, s = math.cos(heading), math.sin(heading)

    def motion(t: float) -> tuple[float, float, float, float]:
        d, v = _distance_travelled(v0, acc, t)
        return x0 + d * c, y0 + d * s, v * c, v * s

    return motion


def _lane_change(
    x0: float, y0: float, direction: float, v0: float, acc: float, shift: float, rate: float, start: float
) -> MotionFn:
    """Drift sideways by `shift` metres at `rate` m/s, beginning at time `start`."""

    def motion(t: float) -> tuple[float, float, float, float]:
        d, v = _distance_travelled(v0, acc, t)
        progress = min(abs(shift), max(0.0, t - start) * rate)
        moving = 0.0 < progress < abs(shift)
        sign = math.copysign(1.0, shift)
        return x0 + direction * d, y0 + sign * progress, direction * v, sign * rate if moving else 0.0

    return motion


def _turn(
    x0: float, y0: float, heading: float, v0: float, acc: float, radius: float, lead_in: float, sweep: float
) -> MotionFn:
    """Drive `lead_in` metres straight, follow an arc through `sweep` radians, then continue straight."""
    c, s = math.cos(heading), math.sin(heading)
    sign = math.copysign(1.0, sweep)
    arc_len = radius * abs(sweep)

    def motion(t: float) -> tuple[float, float, float, float]:
        d, v = _distance_travelled(v0, acc, t)
        on_arc = min(max(0.0, d - lead_in), arc_len)
        after = max(0.0, d - lead_in - arc_len)
        psi = sign * on_arc / radius
        fwd = min(d, lead_in) + radius * math.sin(abs(psi)) + after * math.cos(psi)
        lat = sign * radius * (1.0 - math.cos(psi)) + after * math.sin(psi)
        h = heading + psi
        return x0 + fwd * c - lat * s, y0 + fwd * s + lat * c, v * math.cos(h), v * math.sin(h)

    return motion


def _lane(lane_id: str, xs: np.ndarray, ys: np.ndarray, kind: str = "driving") -> LanePolyline:
    pts = [(round(float(x), 2), round(float(y), 2), 0.02) for x, y in zip(xs, ys)]
    return LanePolyline(lane_id=lane_id, lane_type=kind, points=pts)


def _turn_lane(
    lane_id: str, x0: float, y0: float, heading: float, radius: float, lead_in: float, sweep: float
) -> LanePolyline:
    """Map lane covering the arc of `_turn` with the same arguments."""
    path = _turn(x0, y0, heading, 1.0, 0.0, radius, lead_in, sweep)
    pts = np.array([path(lead_in + s)[:2] for s in np.linspace(0.0, radius * abs(sweep), 18)])
    return _lane(lane_id, pts[:, 0], pts[:, 1], "turn_left" if sweep > 0 else "turn_right")


def _make_agent(
    rng: np.random.Generator, idx: int, cls: AgentClass, motion: MotionFn, heading: float
) -> AgentFn:
    length, width, height = (float(rng.uniform(*r)) for r in _SIZES[cls])

    def at(t: float) -> OrientedBox3D:
        x, y, vx, vy = motion(t)
        yaw = math.atan2(vy, vx) if math.hypot(vx, vy) > 0.2 else heading
        return OrientedBox3D(
            x=x, y=y, z=0.5 * height + 0.02, length=length, width=width, height=height,
            yaw=yaw, vx=vx, vy=vy, agent_class=cls, track_id=f"gt-{idx}",
        )

    return at


def _paths_overlap(a: AgentFn, b: AgentFn, horizon_s: float = 9.0, step_s: float = 0.2) -> bool:
    """True if two scripted agents would ever drive through each other."""
    for k in range(int(horizon_s / step_s) + 1):
        box_a, box_b = a(k * step_s), b(k * step_s)
        if math.hypot(box_a.x - box_b.x, box_a.y - box_b.y) < 7.0 and bev_iou_oriented(box_a, box_b) > 0:
            return True
    return False


def random_scenario(rng: np.random.Generator) -> tuple[HDMap, Callable[[float], tuple[OrientedBox3D, list[OrientedBox3D]]]]:
    """Sample a random road layout, ego motion and set of scripted agents."""
    lane_w = float(rng.uniform(3.2, 3.9))
    n_lanes = int(rng.integers(2, 5))
    ego_lane = int(rng.integers(0, n_lanes))
    ego_y = float(rng.uniform(-4.0, 1.0))
    centres = [ego_y + (k - ego_lane) * lane_w for k in range(n_lanes)]
    # Lanes left of the ego lane may carry oncoming traffic
    first_oncoming = int(rng.integers(ego_lane + 1, n_lanes + 1))
    directions = [1.0 if k < first_oncoming else -1.0 for k in range(n_lanes)]
    highway = rng.random() < 0.3
    vmax = 24.0 if highway else 13.0

    lanes = []
    for k, y in enumerate(centres):
        xs = np.linspace(-40.0, 100.0, 22)[:: int(directions[k])]
        lanes.append(_lane(f"lane-{k}", xs, np.full(22, y)))
    cross_x = float(rng.uniform(8.0, 40.0))
    if not highway and rng.random() < 0.6:
        for k, off in enumerate((-0.5 * lane_w, 0.5 * lane_w)):
            ys = np.linspace(-40.0, 40.0, 22)[:: 1 if k else -1]
            lanes.append(_lane(f"cross-{k}", np.full(22, cross_x + off), ys))
    if rng.random() < 0.3:
        lanes.append(_lane("bike", np.linspace(-40, 100, 22), np.full(22, centres[0] - 2.6), "bike"))

    agents: list[AgentFn] = []
    n_agents = int(rng.integers(4, 11))
    for i in range(n_agents):
        roll = rng.random()
        lane = int(rng.integers(0, n_lanes))
        direction = directions[lane]
        heading = 0.0 if direction > 0 else math.pi
        x0 = float(rng.uniform(-12.0, 45.0))
        y0 = centres[lane] + float(rng.normal(0.0, 0.15))
        v0 = float(rng.uniform(0.25, 1.0) * vmax)
        gentle = float(rng.normal(0.0, 0.5)) if rng.random() < 0.5 else 0.0
        cls = AgentClass.VEHICLE
        if roll < 0.30:
            motion = _straight(x0, y0, heading, v0, gentle)
            # Drive straight past a turn lane, so a turn lane alone does not mean a turn
            if not highway and rng.random() < 0.4:
                sweep = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.9, math.pi / 2))
                lanes.append(
                    _turn_lane(
                        f"turn-{i}", x0, centres[lane], heading,
                        float(rng.uniform(6.0, 16.0)), float(rng.uniform(0.0, 20.0)), sweep,
                    )
                )
        elif roll < 0.40:
            motion = _straight(x0, y0, heading, v0, float(rng.uniform(-4.0, -1.0)))
        elif roll < 0.56:
            shift = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.15) * lane_w)
            motion = _lane_change(
                x0, y0, direction, v0, gentle, shift, float(rng.uniform(0.7, 2.0)), float(rng.uniform(-1.0, 4.0))
            )
        elif roll < 0.70 and not highway:
            sweep = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.9, math.pi / 2))
            radius, lead_in = float(rng.uniform(6.0, 16.0)), float(rng.uniform(0.0, 20.0))
            motion = _turn(
                x0, y0, heading, float(rng.uniform(3.0, 9.0)), float(rng.uniform(-0.8, 0.5)),
                radius, lead_in, sweep,
            )
            # Most turns have a mapped turn lane. Some do not, so motion must still count
            turn_lane = _turn_lane(f"turn-{i}", x0, centres[lane], heading, radius, lead_in, sweep)
            if rng.random() < 0.8:
                lanes.append(turn_lane)
        elif roll < 0.78 and not highway:
            heading = float(rng.choice([-1.0, 1.0])) * math.pi / 2
            motion = _straight(cross_x, -math.copysign(rng.uniform(5.0, 30.0), heading), heading, v0, gentle)
        elif roll < 0.82:
            heading = 0.0
            motion = _straight(x0, centres[0] - float(rng.uniform(2.4, 3.2)), 0.0, 0.0, 0.0)
        elif roll < 0.92 and not highway:
            cls = AgentClass.PEDESTRIAN
            up = rng.random() < 0.5
            heading = float((math.pi / 2 if up else -math.pi / 2) + rng.normal(0.0, 0.15))
            edge = centres[0] - 3.5 if up else centres[-1] + 3.5
            motion = _straight(float(rng.uniform(4.0, 35.0)), edge, heading, float(rng.uniform(0.0, 2.2)), 0.0)
        elif roll < 0.96 and not highway:
            cls = AgentClass.CYCLIST
            heading = 0.0
            motion = _straight(x0, centres[0] - 2.6, 0.0, float(rng.uniform(2.0, 7.5)), 0.0)
        else:
            cls = AgentClass.BARRIER
            heading = 0.0
            motion = _straight(float(rng.uniform(10.0, 45.0)), y0, 0.0, 0.0, 0.0)
        candidate = _make_agent(rng, i, cls, motion, heading)
        if not any(_paths_overlap(candidate, other) for other in agents):
            agents.append(candidate)

    ego_v = float(rng.uniform(0.2, 0.8) * vmax)

    def scenario(t: float) -> tuple[OrientedBox3D, list[OrientedBox3D]]:
        ego = OrientedBox3D(
            x=ego_v * t, y=ego_y, z=0.85, length=4.6, width=1.95, height=1.65,
            vx=ego_v, agent_class=AgentClass.EGO, track_id="ego",
        )
        return ego, [a(t) for a in agents]

    return HDMap(lanes=lanes), scenario


def _future_in_agent_frame(
    target: OrientedBox3D, gt_world: list[tuple[float, float]], ego: OrientedBox3D
) -> np.ndarray:
    yaw = agent_heading(target)
    c, s = math.cos(yaw), math.sin(yaw)
    rel = np.array(gt_world) - np.array([ego.x + target.x, ego.y + target.y])
    return np.column_stack([rel[:, 0] * c + rel[:, 1] * s, -rel[:, 0] * s + rel[:, 1] * c])


def samples_from_seed(seed: int) -> list[Sample]:
    """Simulate one random scene and return (history, neighbors, map, future) training samples."""
    rng = np.random.default_rng(seed)
    hd_map, scenario = random_scenario(rng)
    scene = build_scene(
        scene_id=f"train-{seed}", name="", description="", city="", hd_map=hd_map,
        agent_fn=scenario, n_frames=SCENE_FRAMES, seed=seed,
    )
    out: list[Sample] = []
    for f in range(int(rng.integers(0, 3)), SCENE_FRAMES, 3):
        frame = scene.frames[f]
        ego = frame.ego_pose
        histories = collect_track_histories(scene, f)
        targets = list(frame.tracked_boxes)
        # Hazards dropped in the studio arrive with an exact state and no history: cover that too.
        if frame.gt_boxes and rng.random() < 0.35:
            injected = frame.gt_boxes[int(rng.integers(len(frame.gt_boxes)))]
            targets = [b for b in targets if math.hypot(b.x - injected.x, b.y - injected.y) > MATCH_DIST_M]
            targets.append(injected)
            histories[injected.track_id or ""] = [injected]
        future = [
            {a.track_id: (a.x, a.y) for a in scenario(frame.timestamp_s + (k + 1) * FUTURE_DT_S)[1]}
            for k in range(FUTURE_STEPS)
        ]
        for tgt in targets:
            gt = min(frame.gt_boxes, key=lambda g: math.hypot(g.x - tgt.x, g.y - tgt.y), default=None)
            if gt is None or math.hypot(gt.x - tgt.x, gt.y - tgt.y) > MATCH_DIST_M:
                continue
            h, nb, mp = extract_agent_features(
                target=tgt, history=histories.get(tgt.track_id or "", [tgt]), neighbors=targets,
                hd_map=hd_map, ego_offset=(ego.x, ego.y),
            )
            fut = _future_in_agent_frame(tgt, [step[gt.track_id] for step in future], ego)
            out.append((h, nb, mp, fut.astype(np.float32)))
    return out


def build_training_dataset(
    n_scenes: int, seed: int = 0, workers: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return stacked (histories, neighbors, maps, futures) from `n_scenes` random scenes."""
    seeds = range(seed, seed + n_scenes)
    if workers == 1:
        groups = [samples_from_seed(s) for s in seeds]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            groups = list(pool.map(samples_from_seed, seeds, chunksize=8))
    samples = [s for g in groups for s in g]
    h, nb, mp, fut = (np.stack(col).astype(np.float32) for col in zip(*samples))
    return h, nb, mp, fut
