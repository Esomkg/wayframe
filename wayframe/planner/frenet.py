"""Frenet/MPC lattice trajectory planner with probabilistic multi-modal collision checking."""

from __future__ import annotations

import math

from wayframe.schema import (
    AgentClass,
    AgentForecast,
    CounterfactualObstacle,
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
    """Return (half_length_m, half_width_m) safety footprint for an agent class."""
    if agent_class == AgentClass.VEHICLE:
        return (2.25, 0.98)
    if agent_class == AgentClass.CYCLIST:
        return (0.95, 0.45)
    if agent_class == AgentClass.BARRIER:
        return (1.1, 0.5)
    return (0.45, 0.45)


def _box_half_extents(box: OrientedBox3D | None, agent_class: AgentClass) -> tuple[float, float]:
    """Return yaw-projected (half_length_m, half_width_m) safety footprint."""
    min_hl, min_hw = _agent_extents(agent_class)
    if box is None:
        return (min_hl, min_hw)
    c = abs(math.cos(box.yaw))
    s = abs(math.sin(box.yaw))
    proj_hl = 0.5 * (box.length * c + box.width * s)
    proj_hw = 0.5 * (box.length * s + box.width * c)
    return (max(min_hl, proj_hl), max(min_hw, proj_hw))


def plan_ego_trajectory(
    ego_pose: OrientedBox3D,
    forecasts: list[AgentForecast],
    tracked_boxes: list[OrientedBox3D],
    horizon_s: float = 5.0,
    dt_s: float = 0.2,
    ego_half_length_m: float = 2.3,
    ego_half_width_m: float = 0.98,
) -> tuple[PlannedTrajectory, list[PlannedTrajectory]]:
    """Generate and score a Frenet/MPC lattice of ego trajectories against 6-mode forecasts."""
    n_steps = int(round(horizon_s / dt_s))
    v0 = max(0.5, math.hypot(ego_pose.vx, ego_pose.vy))

    # Build obstacle occupancy timeline from tracked boxes and high-probability forecast modes
    box_by_id = {b.track_id: b for b in tracked_boxes if b.track_id}
    hazard_tubes: list[tuple[float, float, float, list[tuple[float, float]]]] = []
    # Each entry: (weight, comb_hl, comb_hw, [(x_t, y_t) for t=1..n_steps])
    for fc in forecasts:
        ahl, ahw = _box_half_extents(box_by_id.get(fc.track_id), fc.agent_class)
        comb_hl = ego_half_length_m + ahl
        comb_hw = ego_half_width_m + ahw
        for idx, mode in enumerate(fc.modes[:2]):
            if idx > 0 and mode.probability < 0.22:
                continue
            pts = mode.waypoints[:n_steps]
            if len(pts) < n_steps and pts:
                pts = pts + [pts[-1]] * (n_steps - len(pts))
            hazard_tubes.append((mode.probability, comb_hl, comb_hw, pts))

    # Also include defensive constant-velocity kinematic tubes for all tracked/injected boxes
    for b in tracked_boxes:
        ahl, ahw = _box_half_extents(b, b.agent_class)
        pts = [(b.x + b.vx * (k + 1) * dt_s, b.y + b.vy * (k + 1) * dt_s) for k in range(n_steps)]
        hazard_tubes.append((0.8, ego_half_length_m + ahl, ego_half_width_m + ahw, pts))

    lateral_offsets = [0.0, 2.8, -2.8, 3.6, -3.6]
    speed_profiles = [
        (1.0, "cruise"),
        (0.65, "yield"),
        (0.25, "yield"),
        (0.0, "emergency_brake"),
    ]

    candidates: list[PlannedTrajectory] = []
    for lat_off in lateral_offsets:
        for v_scale, base_action in speed_profiles:
            target_v = round(v0 * v_scale, 2)
            max_decel = 8.2 if v_scale == 0.0 else 4.0

            wps: list[tuple[float, float, float]] = []
            x_cur = 0.0
            v_cur = v0
            prev_acc = 0.0
            max_jerk = 0.0
            min_clearance = 99.0
            min_ttc = 99.0
            collision_risk = 0.0

            for k in range(n_steps):
                t = (k + 1) * dt_s
                dv = target_v - v_cur
                if v_scale == 0.0:
                    acc = -max_decel if v_cur > 0.05 else 0.0
                else:
                    acc = max(-max_decel, min(2.5, dv / max(dt_s * 2.0, 0.2)))
                jerk = abs(acc - prev_acc) / dt_s
                max_jerk = max(max_jerk, jerk)
                prev_acc = acc

                v_next = max(0.0, v_cur + acc * dt_s)
                x_cur += 0.5 * (v_cur + v_next) * dt_s
                v_cur = v_next
                y_cur = lat_off * _smoothstep(t / 2.2)
                wps.append((round(x_cur, 2), round(y_cur, 2), round(v_cur, 2)))

                # Signed axis-aligned box clearance (meters) in ego corridor frame
                for prob, comb_hl, comb_hw, tube_pts in hazard_tubes:
                    ox, oy = tube_pts[k]
                    dx = abs(x_cur - ox) - comb_hl
                    dy = abs(y_cur - oy) - comb_hw
                    if dx > 0.0 and dy > 0.0:
                        clearance = math.hypot(dx, dy)
                    else:
                        clearance = max(dx, dy)
                    if clearance < min_clearance:
                        min_clearance = clearance
                    if clearance < 0.8:
                        if t < min_ttc:
                            min_ttc = t
                        collision_risk += prob * max(0.0, 1.0 - clearance) * (2.0 if clearance < 0.0 else 0.5)

            is_safe = min_clearance > 0.0
            if abs(lat_off) > 0.5 and v_scale >= 0.65:
                action = "nudge_left" if lat_off > 0 else "nudge_right"
            elif v_scale == 0.0:
                action = "emergency_brake"
            else:
                action = base_action

            # Composite cost: safety first (penalize penetration depth + high speed when unsafe), then progress/comfort
            penetration_penalty = 140.0 * max(0.0, -min_clearance)
            unsafe_speed_penalty = 0.0 if is_safe else (120.0 + 4.5 * target_v)
            cost = (
                unsafe_speed_penalty
                + penetration_penalty
                + 35.0 * collision_risk
                + 2.2 * abs(lat_off)
                + 1.6 * abs(v0 - target_v)
                + 0.15 * max_jerk
                + (8.0 if action == "emergency_brake" else 0.0)
            )

            candidates.append(
                PlannedTrajectory(
                    waypoints=wps,
                    lateral_offset_m=lat_off,
                    target_speed_mps=target_v,
                    min_ttc_s=round(float(min(min_ttc, 10.0)), 2),
                    min_clearance_m=round(float(max(-5.0, min(min_clearance, 50.0))), 2),
                    max_jerk_mps3=round(float(max_jerk), 2),
                    action=action,
                    is_safe=is_safe,
                    cost=round(float(cost), 3),
                )
            )

    candidates.sort(key=lambda c: c.cost)
    return candidates[0], candidates
