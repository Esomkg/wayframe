"""Frenet/MPC lattice trajectory planner with probabilistic multi-modal collision checking."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np

from wayframe.planner.rules import RoadModel, fails_to_yield, is_pedestrian
from wayframe.schema import (
    AgentClass,
    AgentForecast,
    CounterfactualObstacle,
    HDMap,
    OrientedBox3D,
    PlannedTrajectory,
)

_OBSTACLE_DEFAULTS = {
    "jaywalker": (AgentClass.PEDESTRIAN, 0.7, 0.7, 1.75, 0.0, 1.6),
    "stalled_vehicle": (AgentClass.VEHICLE, 4.6, 1.95, 1.55, 0.0, 0.0),
    "cut_in": (AgentClass.VEHICLE, 4.5, 1.9, 1.5, 8.0, -1.5),
    "construction_cone": (AgentClass.BARRIER, 0.8, 0.8, 0.9, 0.0, 0.0),
}


def obstacle_to_box(obs: CounterfactualObstacle) -> OrientedBox3D:
    """Convert a user-injected counterfactual obstacle into a 3D OrientedBox3D."""
    cls, dl, dw, dh, dvx, dvy = _OBSTACLE_DEFAULTS[obs.kind]
    vx = obs.vx if abs(obs.vx) > 1e-6 or obs.kind == "stalled_vehicle" else dvx
    vy = obs.vy if abs(obs.vy) > 1e-6 or obs.kind in ("stalled_vehicle", "construction_cone") else dvy
    yaw = obs.yaw if abs(obs.yaw) > 1e-6 else (math.atan2(vy, vx) if math.hypot(vx, vy) > 0.2 else 0.0)
    return OrientedBox3D(
        x=obs.x,
        y=obs.y,
        z=round((obs.height if obs.height is not None else dh) * 0.5, 3),
        length=obs.length if obs.length is not None else dl,
        width=obs.width if obs.width is not None else dw,
        height=obs.height if obs.height is not None else dh,
        yaw=round(yaw, 4),
        vx=vx,
        vy=vy,
        agent_class=cls,
        confidence=1.0,
        track_id=f"cf-{obs.obstacle_id}",
    )


def _agent_extents(agent_class: AgentClass) -> tuple[float, float]:
    """Return a typical (half_length_m, half_width_m) for an agent class of unknown size."""
    if agent_class == AgentClass.VEHICLE:
        return (2.25, 0.98)
    if agent_class == AgentClass.CYCLIST:
        return (0.95, 0.45)
    if agent_class == AgentClass.BARRIER:
        return (1.1, 0.5)
    return (0.45, 0.45)


def _path_yaws(points: np.ndarray, start: tuple[float, float], yaw0: float) -> np.ndarray:
    """Heading at each step of a predicted path, so the footprint turns with the agent."""
    steps = np.diff(np.vstack([np.array([start]), points]), axis=0)
    yaws = np.empty(len(points))
    yaw = yaw0
    for k, (dx, dy) in enumerate(steps):
        if math.hypot(dx, dy) > 0.1:
            yaw = math.atan2(dy, dx)
        yaws[k] = yaw
    return yaws


@dataclass
class _HazardSet:
    """H predicted agent paths over T steps."""

    weights: np.ndarray  # (H,)
    half_sizes: np.ndarray  # (H, 2) half length, half width
    positions: np.ndarray  # (H, T, 2)
    cos: np.ndarray  # (H, T)
    sin: np.ndarray  # (H, T)
    pedestrian: np.ndarray  # (H,) bool

    def near(self, xs: np.ndarray, ys: np.ndarray, reach_m: float) -> _HazardSet | None:
        """Leave out paths that are never within `reach_m` of where the car could be at that time."""
        x, y = self.positions[:, :, 0], self.positions[:, :, 1]
        close = (x > xs.min(axis=0) - reach_m) & (x < xs.max(axis=0) + reach_m)
        close &= (y > ys.min(axis=0) - reach_m) & (y < ys.max(axis=0) + reach_m)
        keep = close.any(axis=1)
        return _HazardSet(*(getattr(self, f.name)[keep] for f in fields(self))) if keep.any() else None

    def clearance(
        self, xs: np.ndarray, ys: np.ndarray, ego_half: tuple[float, float], slopes: np.ndarray | None = None
    ) -> np.ndarray:
        """Signed gap (..., H, T) between the ego box and each rotated agent box; <= 0 means contact.

        `xs` and `ys` are (T,), or (C, 1, T) to check many ego paths at once. With `slopes` (dy/dx, same
        shape) the ego box turns with its path, otherwise it always faces along +x.

        Uses the separating-axis test, so contact is exact. A positive gap is never overstated.
        """
        hl, hw = self.half_sizes[:, :1], self.half_sizes[:, 1:]
        cos, sin = self.cos, self.sin
        dx, dy = xs - self.positions[:, :, 0], ys - self.positions[:, :, 1]
        if slopes is not None:
            # Work in the car's own frame
            ec = 1.0 / np.sqrt(1.0 + slopes * slopes)
            es = slopes * ec
            dx, dy = dx * ec + dy * es, dy * ec - dx * es
            cos, sin = cos * ec + sin * es, sin * ec - cos * es
        c, s = np.abs(cos), np.abs(sin)
        gap_x = np.abs(dx) - ego_half[0] - (hl * c + hw * s)
        gap_y = np.abs(dy) - ego_half[1] - (hl * s + hw * c)
        gap_l = np.abs(dx * cos + dy * sin) - hl - (ego_half[0] * c + ego_half[1] * s)
        gap_w = np.abs(dy * cos - dx * sin) - hw - (ego_half[0] * s + ego_half[1] * c)
        corner = np.where((gap_x > 0.0) & (gap_y > 0.0), np.hypot(gap_x, gap_y), -np.inf)
        return np.maximum.reduce([gap_x, gap_y, gap_l, gap_w, corner])


@dataclass(frozen=True)
class PlannerConfig:
    """Lattice and risk settings, tuned on random scenes and not on the four app scenes."""

    lateral_offsets: tuple[float, ...] = (0.0, 0.9, -0.9, 1.8, -1.8, 2.8, -2.8, 3.6, -3.6)
    # (target speed as a share of current speed, max deceleration in m/s^2)
    speed_profiles: tuple[tuple[float, float], ...] = (
        (1.0, 4.0), (1.25, 4.0), (0.8, 4.0), (0.6, 4.0), (0.4, 4.0), (0.2, 4.0), (0.0, 4.0), (0.0, 8.2),
    )
    # Slow, then go: (braking in m/s^2, seconds of braking) before returning to current speed, to
    # let someone cross without stopping
    slow_then_go: tuple[tuple[float, float], ...] = ((2.5, 0.8), (4.0, 0.8), (4.0, 1.4), (6.0, 1.0))
    min_mode_probability: float = 0.04
    kinematic_weight: float = 0.5
    lane_settle_s: float = 1.0
    margin_m: float = 0.35
    margin_growth_mps: float = 0.22
    parked_margin_m: float = 0.35  # the same pair, for things that are not going anywhere
    parked_margin_growth_mps: float = 0.22
    ignore_beyond_m: float | None = None  # skip agents never this close, to plan faster; used when driving
    ego_box_turns: bool = False  # check the car at its true angle; used when driving
    min_lane_change_m: float = 10.0  # shortest distance to move sideways in
    risk_weight: float = 1500.0
    risk_decay_s: float = 4.0
    near_miss_weight: float = 0.35
    # Rules sit between comfort and safety: worth real delay, but not worth hitting someone
    progress_weight: float = 1.6
    change_of_mind_weight: float = 4.0  # per metre between this sideways target and the last
    blocked_lane_weight: float = 0.0  # staying behind something parked in the lane; used when driving
    boxed_in_weight: float = 0.0  # ending up too close behind something parked to pull out; used when driving
    off_road_weight: float = 250.0
    oncoming_weight: float = 25.0
    yield_weight: float = 120.0
    speeding_weight: float = 40.0


DEFAULT_CONFIG = PlannerConfig()


@dataclass(frozen=True)
class EgoMotion:
    """Where the car is in a manoeuvre, so that replanning continues it instead of starting again.

    Sideways values are relative to the lane the car wants to be in, positive to the left.
    """

    cruise_speed: float  # m/s the car returns to when nothing is in the way
    offset: float = 0.0  # m from the middle of its lane
    slope: float = 0.0  # sideways metres per metre forward
    curvature: float = 0.0  # change of slope per metre forward
    previous_target: float | None = None  # sideways target of the last plan


@dataclass(frozen=True)
class LateralPath:
    """Smooth sideways path y(x) from the current state to `shift`, arriving straight at `length_m`."""

    shift: float
    length_m: float
    slope: float = 0.0
    curvature: float = 0.0

    def at(self, x: np.ndarray | float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (y, slope, curvature) at distance x."""
        length = self.length_m
        u = np.clip(np.asarray(x, dtype=np.float64) / length, 0.0, 1.0)
        a1, a2 = self.slope * length, 0.5 * self.curvature * length * length
        r0, r1, r2 = self.shift - a1 - a2, -a1 - 2.0 * a2, -2.0 * a2
        a3 = 10.0 * r0 - 4.0 * r1 + 0.5 * r2
        a4 = -15.0 * r0 + 7.0 * r1 - r2
        a5 = 6.0 * r0 - 3.0 * r1 + 0.5 * r2
        y = u * (a1 + u * (a2 + u * (a3 + u * (a4 + u * a5))))
        dy = a1 + u * (2.0 * a2 + u * (3.0 * a3 + u * (4.0 * a4 + u * 5.0 * a5)))
        ddy = 2.0 * a2 + u * (6.0 * a3 + u * (12.0 * a4 + u * 20.0 * a5))
        return y, dy / length, ddy / (length * length)


@dataclass(frozen=True)
class EgoRollout:
    """Unrounded motion of the chosen plan, for driving along it."""

    xs: np.ndarray
    ys: np.ndarray
    vs: np.ndarray
    path: LateralPath


def _speed_rollout(
    v0: float, target_v: float, decel: float, n_steps: int, dt: float, brake_s: float = 0.0
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (distance, speed, max_jerk) for one speed profile.

    With `brake_s` set, the car first brakes at `decel` for that long, then heads for its target speed.
    """
    x = prev_acc = max_jerk = 0.0
    v_cur = v0
    xs, vs = np.empty(n_steps), np.empty(n_steps)
    for k in range(n_steps):
        braking = (k + 1) * dt <= brake_s + 1e-6
        acc = -decel if braking else max(-decel, min(2.5, (target_v - v_cur) / dt))
        max_jerk = max(max_jerk, abs(acc - prev_acc) / dt)
        prev_acc = acc
        v_next = max(0.0, v_cur + acc * dt)
        x += 0.5 * (v_cur + v_next) * dt
        v_cur = v_next
        xs[k], vs[k] = x, v_cur
    return xs, vs, max_jerk


def _hazards(
    forecasts: list[AgentForecast],
    tracked_boxes: list[OrientedBox3D],
    n_steps: int,
    dt: float,
    cfg: PlannerConfig,
) -> _HazardSet | None:
    """Collect every plausible future path of every agent."""
    box_by_id = {b.track_id: b for b in tracked_boxes if b.track_id}
    weights: list[float] = []
    sizes: list[tuple[float, float]] = []
    paths: list[np.ndarray] = []
    yaws: list[np.ndarray] = []
    pedestrian: list[bool] = []

    def add(weight: float, box: OrientedBox3D | None, cls: AgentClass, pts: np.ndarray) -> None:
        weights.append(weight)
        pedestrian.append(is_pedestrian(cls))
        sizes.append((0.5 * box.length, 0.5 * box.width) if box is not None else _agent_extents(cls))
        paths.append(pts)
        start = (box.x, box.y) if box is not None else (float(pts[0, 0]), float(pts[0, 1]))
        yaws.append(_path_yaws(pts, start, box.yaw if box is not None else 0.0))

    for fc in forecasts:
        for mode in fc.modes:
            if mode.probability < cfg.min_mode_probability or not mode.waypoints:
                continue
            pts = np.array(mode.waypoints[:n_steps], dtype=np.float64)
            if len(pts) < n_steps:
                pts = np.vstack([pts, np.repeat(pts[-1:], n_steps - len(pts), axis=0)])
            add(mode.probability, box_by_id.get(fc.track_id), fc.agent_class, pts)

    # Constant-velocity path for every box, in case the forecaster misses the obvious
    t = np.arange(1, n_steps + 1) * dt
    for b in tracked_boxes:
        add(cfg.kinematic_weight, b, b.agent_class, np.column_stack([b.x + b.vx * t, b.y + b.vy * t]))
        # A vehicle drifting sideways along the road is changing lane and will straighten up, so
        # also guard the path where its sideways speed fades out
        if abs(b.vx) > 3.0 and abs(b.vx) > 3.0 * abs(b.vy) and abs(b.vy) > 0.3:
            tau = cfg.lane_settle_s
            drift = b.vy * tau * (1.0 - np.exp(-t / tau))
            add(cfg.kinematic_weight, b, b.agent_class, np.column_stack([b.x + b.vx * t, b.y + drift]))
    if not paths:
        return None
    yaw = np.stack(yaws)
    return _HazardSet(
        np.array(weights), np.array(sizes), np.stack(paths), np.cos(yaw), np.sin(yaw), np.array(pedestrian)
    )


def _action_name(lat_off: float, scale: float, decel: float) -> str:
    if scale == 0.0 and decel > 5.0:
        return "emergency_brake"
    if abs(lat_off) > 0.5 and scale >= 0.6:
        return "nudge_left" if lat_off > 0 else "nudge_right"
    return "cruise" if scale >= 1.0 else "yield"


def plan_ego_trajectory(
    ego_pose: OrientedBox3D,
    forecasts: list[AgentForecast],
    tracked_boxes: list[OrientedBox3D],
    horizon_s: float = 5.0,
    dt_s: float = 0.2,
    ego_half_length_m: float = 2.3,
    ego_half_width_m: float = 0.98,
    config: PlannerConfig = DEFAULT_CONFIG,
    hd_map: HDMap | None = None,
) -> tuple[PlannedTrajectory, list[PlannedTrajectory]]:
    """Plan from the middle of the lane at the current speed. See `plan_from_motion`."""
    v0 = max(0.5, math.hypot(ego_pose.vx, ego_pose.vy))
    candidates, _ = plan_from_motion(
        ego_pose, v0, EgoMotion(cruise_speed=v0), forecasts, tracked_boxes, horizon_s, dt_s,
        ego_half_length_m, ego_half_width_m, config, hd_map,
    )
    return candidates[0], candidates


MIN_LENGTH_PER_SHIFT = 2.7  # metres forward per metre sideways: the car cannot turn sharper than this
PULL_OUT_ROOM_M = 8.0  # gap needed to steer around something from a standstill


def _parked_ahead(boxes: list[OrientedBox3D], look_m: float = 45.0) -> list[OrientedBox3D]:
    """Things ahead that are not going anywhere. People do not count: they may walk on."""
    return [
        b for b in boxes
        if 0.0 < b.x < look_m and math.hypot(b.vx, b.vy) < 0.5 and not is_pedestrian(b.agent_class)
    ]


def _in_line(box: OrientedBox3D, y: np.ndarray | float, ego_half_width_m: float) -> np.ndarray | bool:
    return abs(box.y - y) < 0.5 * box.width + ego_half_width_m


def plan_from_motion(
    ego_pose: OrientedBox3D,
    v0: float,
    motion: EgoMotion,
    forecasts: list[AgentForecast],
    tracked_boxes: list[OrientedBox3D],
    horizon_s: float = 5.0,
    dt_s: float = 0.2,
    ego_half_length_m: float = 2.3,
    ego_half_width_m: float = 0.98,
    config: PlannerConfig = DEFAULT_CONFIG,
    hd_map: HDMap | None = None,
    keep: int | None = None,
) -> tuple[list[PlannedTrajectory], EgoRollout]:
    """Score a lattice of ego trajectories against every plausible forecast mode.

    Risk is the probability-weighted chance of contact, where the safety margin widens with time
    because forecasts get less certain. Earlier contact counts for more than later contact.

    With `hd_map`, leaving the drivable lanes, using oncoming lanes and speeding are penalised.
    Going ahead of a pedestrian the car could have stopped for is always penalised.

    Returns the best `keep` candidates (all if None), best first, and the exact motion of the best.
    """
    cfg = config
    n_steps = int(round(horizon_s / dt_s))
    times = np.arange(1, n_steps + 1) * dt_s
    hazards = _hazards(forecasts, tracked_boxes, n_steps, dt_s, cfg)
    road = RoadModel.from_map(hd_map, ego_pose)
    ego_half = (ego_half_length_m, ego_half_width_m)
    decay = np.exp(-times / cfg.risk_decay_s)

    profiles = [(scale, decel, 0.0) for scale, decel in cfg.speed_profiles]
    # Leave out any that would stop the car: "wait, then go" can win again at every replan and never happen
    profiles += [(1.0, decel, brake_s) for decel, brake_s in cfg.slow_then_go if v0 > decel * brake_s]
    parked = _parked_ahead(tracked_boxes)
    dead_end = {
        o: any(_in_line(b, o - motion.offset, ego_half_width_m) for b in parked)
        for o in cfg.lateral_offsets
    }
    lane_change_m = max(cfg.min_lane_change_m, 2.2 * v0)
    speeds = [
        (scale, decel, brake_s, _speed_rollout(v0, motion.cruise_speed * scale, decel, n_steps, dt_s, brake_s))
        for scale, decel, brake_s in profiles
    ]
    speed_xs = np.stack([s[3][0] for s in speeds])
    lattice, slopes = [], []
    for lat_off in cfg.lateral_offsets:
        shift = lat_off - motion.offset
        path = LateralPath(shift, max(lane_change_m, MIN_LENGTH_PER_SHIFT * abs(shift)), motion.slope, motion.curvature)
        sideways, path_slopes, _ = path.at(speed_xs)
        slopes.append(path_slopes)
        for (scale, decel, brake_s, (xs, vs, max_jerk)), ys in zip(speeds, sideways):
            lattice.append((lat_off, scale, decel, brake_s, path, xs, ys, vs, max_jerk))
    all_x = np.stack([c[5] for c in lattice])
    all_y = np.stack([c[6] for c in lattice])
    if road is not None:
        # One batched query for the whole lattice: far quicker than one per candidate
        off_road = road.off_road_m(all_x.ravel(), all_y.ravel(), ego_half_width_m).reshape(len(lattice), -1).max(axis=1)
        oncoming = road.in_oncoming(all_x.ravel(), all_y.ravel()).reshape(len(lattice), -1).any(axis=1)
    crossing = []
    if hazards is not None and cfg.ignore_beyond_m is not None:
        hazards = hazards.near(all_x, all_y, cfg.ignore_beyond_m)
    if hazards is not None:
        # People who never come near any candidate path cannot be cut up
        reach = max(abs(o) for o in cfg.lateral_offsets) + ego_half_width_m + 2.0
        crossing = [
            h
            for h in np.nonzero(hazards.pedestrian)[0]
            if (np.abs(hazards.positions[h, :, 1]) < reach).any() and hazards.positions[h, :, 0].max() > 0.0
        ]

    n_paths = len(lattice)
    boxed_in = np.zeros(n_paths)
    for b in parked:
        room = b.x - 0.5 * b.length - ego_half_length_m - all_x[:, -1]
        short = np.where(room > 0.0, 1.0 - room / PULL_OUT_ROOM_M, 0.0) * _in_line(b, all_y[:, -1], ego_half_width_m)
        boxed_in = np.maximum(boxed_in, short)
    pushing_in = np.zeros(n_paths)
    for h in crossing:
        pushing_in += hazards.weights[h] * fails_to_yield(
            all_x, all_y, v0, hazards.positions[h], float(hazards.half_sizes[h].max()), ego_half
        )
    risks, clearances, ttcs = np.zeros(n_paths), np.full(n_paths, 50.0), np.full(n_paths, 10.0)
    if hazards is not None:
        clearance = hazards.clearance(
            all_x[:, None, :], all_y[:, None, :], ego_half,
            np.concatenate(slopes)[:, None, :] if cfg.ego_box_turns else None,
        )
        parked = ~hazards.pedestrian & (np.ptp(hazards.positions, axis=1).max(axis=1) < 1.0)
        growth = np.where(parked, cfg.parked_margin_growth_mps, cfg.margin_growth_mps)
        margin = np.where(parked, cfg.parked_margin_m, cfg.margin_m)[:, None] + growth[:, None] * times
        # 0 beyond the margin, 1 at contact, then flat: contact is contact
        closeness = np.clip(1.0 - clearance / margin, 0.0, 1.0)
        severity = np.where(clearance <= 0.0, 1.0, cfg.near_miss_weight * closeness**2) * decay
        risks = severity.max(axis=2) @ hazards.weights
        nearest = clearance.min(axis=1)  # over agents, per path and step
        clearances = nearest.min(axis=1)
        near = nearest < 0.8
        ttcs = np.where(near.any(axis=1), times[near.argmax(axis=1)], 10.0)
        # Where nothing is contact-free, prefer the slower impact
        impact_speed = np.stack([c[7] for c in lattice])[np.arange(n_paths), (nearest <= 0.0).argmax(axis=1)]
        risks = risks + np.where(clearances <= 0.0, 0.02 * impact_speed, 0.0)

    scored: list[tuple[float, int, dict]] = []
    for i, (lat_off, scale, decel, brake_s, _, xs, ys, vs, max_jerk) in enumerate(lattice):
        risk, min_clearance, min_ttc = float(risks[i]), float(clearances[i]), float(ttcs[i])
        action = "yield" if brake_s and abs(lat_off) <= 0.5 else _action_name(lat_off, scale, decel)
        rules = cfg.blocked_lane_weight * dead_end[lat_off] + cfg.boxed_in_weight * float(boxed_in[i])
        if road is not None:
            if off_road[i] > 0.15:
                rules += cfg.off_road_weight
            rules += cfg.oncoming_weight * float(oncoming[i])
            rules += cfg.speeding_weight * float(vs.max() > max(road.speed_limit_mps, v0) + 0.1)
        if hazards is not None:
            rules += cfg.yield_weight * min(1.0, float(pushing_in[i]))
        cost = (
            cfg.risk_weight * risk
            + rules
            + 2.2 * abs(lat_off)
            + cfg.progress_weight * abs(motion.cruise_speed * (1.0 - scale))
            + 0.8 * decel * brake_s
            + 0.05 * max_jerk
            + (8.0 if action == "emergency_brake" else 0.0)
        )
        if motion.previous_target is not None:
            cost += cfg.change_of_mind_weight * abs(lat_off - motion.previous_target)
        scored.append(
            (
                round(cost, 3),
                i,
                {
                    "lateral_offset_m": lat_off,
                    "target_speed_mps": round(motion.cruise_speed * scale, 2),
                    "min_ttc_s": round(min(min_ttc, 10.0), 2),
                    "min_clearance_m": round(max(-5.0, min(min_clearance, 50.0)), 2),
                    "max_jerk_mps3": round(max_jerk, 2),
                    "action": action,
                    "is_safe": min_clearance > 0.0,
                },
            )
        )

    scored.sort(key=lambda c: c[:2])
    candidates = [
        PlannedTrajectory(
            waypoints=np.round(np.column_stack([lattice[i][5], lattice[i][6], lattice[i][7]]), 2).tolist(),
            cost=cost,
            **fields,
        )
        for cost, i, fields in scored[:keep]
    ]
    _, _, _, _, path, xs, ys, vs, _ = lattice[scored[0][1]]
    return candidates, EgoRollout(xs, ys, vs, path)
