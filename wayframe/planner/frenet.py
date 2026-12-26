"""Frenet/MPC lattice trajectory planner with probabilistic multi-modal collision checking."""

from __future__ import annotations

import math
from dataclasses import dataclass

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


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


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

    def clearance(self, xs: np.ndarray, ys: np.ndarray, ego_half: tuple[float, float]) -> np.ndarray:
        """Signed gap (H, T) between the ego box and each rotated agent box; <= 0 means contact.

        Uses the separating-axis test, so contact is exact. A positive gap is never overstated.
        """
        hl, hw = self.half_sizes[:, :1], self.half_sizes[:, 1:]
        c, s = np.abs(self.cos), np.abs(self.sin)
        dx, dy = xs - self.positions[:, :, 0], ys - self.positions[:, :, 1]
        gap_x = np.abs(dx) - ego_half[0] - (hl * c + hw * s)
        gap_y = np.abs(dy) - ego_half[1] - (hl * s + hw * c)
        gap_l = np.abs(dx * self.cos + dy * self.sin) - hl - (ego_half[0] * c + ego_half[1] * s)
        gap_w = np.abs(dy * self.cos - dx * self.sin) - hw - (ego_half[0] * s + ego_half[1] * c)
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
    risk_weight: float = 1500.0
    risk_decay_s: float = 4.0
    near_miss_weight: float = 0.35
    # Rules sit between comfort and safety: worth real delay, but not worth hitting someone
    progress_weight: float = 1.6
    off_road_weight: float = 250.0
    oncoming_weight: float = 25.0
    yield_weight: float = 120.0
    speeding_weight: float = 40.0


DEFAULT_CONFIG = PlannerConfig()


def _ego_rollout(
    v0: float, scale: float, decel: float, lat_off: float, n_steps: int, dt: float, brake_s: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (x, y, speed, max_jerk) for one candidate.

    With `brake_s` set, the car first brakes at `decel` for that long, then heads for its target speed.
    The lateral move follows distance travelled, so a car that stops also stops moving sideways.
    """
    target_v = v0 * scale
    lane_change_m = max(10.0, 2.2 * v0)
    x = prev_acc = max_jerk = 0.0
    v_cur = v0
    xs, ys, vs = np.empty(n_steps), np.empty(n_steps), np.empty(n_steps)
    for k in range(n_steps):
        braking = (k + 1) * dt <= brake_s + 1e-6
        acc = -decel if braking else max(-decel, min(2.5, (target_v - v_cur) / dt))
        max_jerk = max(max_jerk, abs(acc - prev_acc) / dt)
        prev_acc = acc
        v_next = max(0.0, v_cur + acc * dt)
        x += 0.5 * (v_cur + v_next) * dt
        v_cur = v_next
        xs[k], ys[k], vs[k] = x, lat_off * _smoothstep(x / lane_change_m), v_cur
    return xs, ys, vs, max_jerk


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
    """Score a lattice of ego trajectories against every plausible forecast mode.

    Risk is the probability-weighted chance of contact, where the safety margin widens with time
    because forecasts get less certain. Earlier contact counts for more than later contact.

    With `hd_map`, leaving the drivable lanes, using oncoming lanes and speeding are penalised.
    Going ahead of a pedestrian the car could have stopped for is always penalised.
    """
    cfg = config
    n_steps = int(round(horizon_s / dt_s))
    v0 = max(0.5, math.hypot(ego_pose.vx, ego_pose.vy))
    times = np.arange(1, n_steps + 1) * dt_s
    hazards = _hazards(forecasts, tracked_boxes, n_steps, dt_s, cfg)
    road = RoadModel.from_map(hd_map, ego_pose)
    ego_half = (ego_half_length_m, ego_half_width_m)
    margin = cfg.margin_m + cfg.margin_growth_mps * times
    decay = np.exp(-times / cfg.risk_decay_s)

    profiles = [(scale, decel, 0.0) for scale, decel in cfg.speed_profiles]
    profiles += [(1.0, decel, brake_s) for decel, brake_s in cfg.slow_then_go]
    lattice = [
        (lat_off, scale, decel, brake_s, _ego_rollout(v0, scale, decel, lat_off, n_steps, dt_s, brake_s))
        for lat_off in cfg.lateral_offsets
        for scale, decel, brake_s in profiles
    ]
    if road is not None:
        # One batched query for the whole lattice: far quicker than one per candidate
        all_x = np.concatenate([r[0] for *_, r in lattice])
        all_y = np.concatenate([r[1] for *_, r in lattice])
        off_road = road.off_road_m(all_x, all_y, ego_half_width_m).reshape(len(lattice), -1).max(axis=1)
        oncoming = road.in_oncoming(all_x, all_y).reshape(len(lattice), -1).any(axis=1)
    crossing = []
    if hazards is not None:
        # People who never come near any candidate path cannot be cut up
        reach = max(abs(o) for o in cfg.lateral_offsets) + ego_half_width_m + 2.0
        crossing = [
            h
            for h in np.nonzero(hazards.pedestrian)[0]
            if (np.abs(hazards.positions[h, :, 1]) < reach).any() and hazards.positions[h, :, 0].max() > 0.0
        ]

    candidates: list[PlannedTrajectory] = []
    for i, (lat_off, scale, decel, brake_s, (xs, ys, vs, max_jerk)) in enumerate(lattice):
        risk, min_clearance, min_ttc = 0.0, 50.0, 10.0
        if hazards is not None:
            clearance = hazards.clearance(xs, ys, ego_half)
            # 0 beyond the margin, 1 at contact, then flat: contact is contact
            closeness = np.clip(1.0 - clearance / margin, 0.0, 1.0)
            per_hazard = np.max(np.where(clearance <= 0.0, 1.0, cfg.near_miss_weight * closeness**2) * decay, axis=1)
            risk = float(np.sum(hazards.weights * per_hazard))
            min_clearance = float(clearance.min())
            near = np.nonzero((clearance < 0.8).any(axis=0))[0]
            min_ttc = float(times[near[0]]) if len(near) else 10.0
            if min_clearance <= 0.0:
                # Nothing is contact-free here: prefer the slower impact
                k = int(np.nonzero((clearance <= 0.0).any(axis=0))[0][0])
                risk += 0.02 * float(vs[k])

        action = "yield" if brake_s and abs(lat_off) <= 0.5 else _action_name(lat_off, scale, decel)
        rules = 0.0
        if road is not None:
            if off_road[i] > 0.15:
                rules += cfg.off_road_weight
            rules += cfg.oncoming_weight * float(oncoming[i])
            rules += cfg.speeding_weight * float(vs.max() > max(road.speed_limit_mps, v0) + 0.1)
        if hazards is not None:
            pushing_in = sum(
                float(hazards.weights[h])
                for h in crossing
                if fails_to_yield(
                    xs, ys, v0, hazards.positions[h], float(hazards.half_sizes[h].max()), ego_half
                )
            )
            rules += cfg.yield_weight * min(1.0, pushing_in)
        cost = (
            cfg.risk_weight * risk
            + rules
            + 2.2 * abs(lat_off)
            + cfg.progress_weight * abs(v0 * (1.0 - scale))
            + 0.8 * decel * brake_s
            + 0.05 * max_jerk
            + (8.0 if action == "emergency_brake" else 0.0)
        )
        candidates.append(
            PlannedTrajectory(
                waypoints=[
                    (round(float(x), 2), round(float(y), 2), round(float(v), 2))
                    for x, y, v in zip(xs, ys, vs)
                ],
                lateral_offset_m=lat_off,
                target_speed_mps=round(v0 * scale, 2),
                min_ttc_s=round(min(min_ttc, 10.0), 2),
                min_clearance_m=round(max(-5.0, min(min_clearance, 50.0)), 2),
                max_jerk_mps3=round(max_jerk, 2),
                action=action,
                is_safe=min_clearance > 0.0,
                cost=round(cost, 3),
            )
        )

    candidates.sort(key=lambda c: c.cost)
    return candidates[0], candidates
