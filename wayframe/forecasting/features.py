"""Agent-centric VectorNet feature extraction and NMS trajectory post-processing."""

from __future__ import annotations

import math

import numpy as np

from wayframe.schema import AgentClass, AgentForecast, HDMap, OrientedBox3D, TrajectoryMode

T_HIST = 10
N_NEIGHBORS = 8
P_LANES = 8
S_LANE_PTS = 10
HIST_DIM = 7  # x, y, vx, vy, cos_yaw, sin_yaw, agent class
MAP_DIM = 6  # x0, y0, dx, dy, is_turn_lane, is_bike_or_shoulder

_CLASS_NORM = {
    AgentClass.VEHICLE: 0.25,
    AgentClass.PEDESTRIAN: 0.5,
    AgentClass.CYCLIST: 0.75,
    AgentClass.BARRIER: 1.0,
    AgentClass.EGO: 0.0,
}


def _world_to_agent(
    x: float, y: float, origin_x: float, origin_y: float, cos_y: float, sin_y: float
) -> tuple[float, float]:
    dx = x - origin_x
    dy = y - origin_y
    return (dx * cos_y + dy * sin_y, -dx * sin_y + dy * cos_y)


def _agent_to_world(
    lx: float, ly: float, origin_x: float, origin_y: float, cos_y: float, sin_y: float
) -> tuple[float, float]:
    return (origin_x + lx * cos_y - ly * sin_y, origin_y + lx * sin_y + ly * cos_y)


def agent_heading(box: OrientedBox3D) -> float:
    """Heading of the agent-centric frame: velocity direction when moving, else box yaw."""
    if math.hypot(box.vx, box.vy) > 0.8:
        return math.atan2(box.vy, box.vx)
    return box.yaw


def extract_agent_features(
    target: OrientedBox3D,
    history: list[OrientedBox3D],
    neighbors: list[OrientedBox3D],
    hd_map: HDMap,
    ego_offset: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build canonical agent-centric feature tensors for a single target agent."""
    ox, oy = target.x, target.y
    yaw = agent_heading(target)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    # 1. Agent history (T_HIST, HIST_DIM)
    hist_arr = np.zeros((T_HIST, HIST_DIM), dtype=np.float32)
    padded = ([history[0]] * max(0, T_HIST - len(history)) + history)[-T_HIST:] if history else [target] * T_HIST
    cls = _CLASS_NORM.get(target.agent_class, 0.25)
    for i, b in enumerate(padded):
        lx, ly = _world_to_agent(b.x, b.y, ox, oy, cos_y, sin_y)
        lvx = b.vx * cos_y + b.vy * sin_y
        lvy = -b.vx * sin_y + b.vy * cos_y
        dyaw = b.yaw - yaw
        hist_arr[i] = [lx, ly, lvx, lvy, math.cos(dyaw), math.sin(dyaw), cls]

    # 2. Nearest neighbors (N_NEIGHBORS, 6)
    nb_arr = np.zeros((N_NEIGHBORS, 6), dtype=np.float32)
    others = [n for n in neighbors if n.track_id != target.track_id]
    others.sort(key=lambda n: math.hypot(n.x - ox, n.y - oy))
    for i, nb in enumerate(others[:N_NEIGHBORS]):
        lx, ly = _world_to_agent(nb.x, nb.y, ox, oy, cos_y, sin_y)
        lvx = nb.vx * cos_y + nb.vy * sin_y
        lvy = -nb.vx * sin_y + nb.vy * cos_y
        nb_arr[i] = [lx, ly, lvx, lvy, _CLASS_NORM.get(nb.agent_class, 0.25), 1.0]

    # 3. Nearest HD map lane polylines (P_LANES, S_LANE_PTS, MAP_DIM)
    map_arr = np.zeros((P_LANES, S_LANE_PTS, MAP_DIM), dtype=np.float32)
    ego_x, ego_y = ego_offset
    ranked_lanes = []
    for lane in hd_map.lanes:
        if len(lane.points) < 2:
            continue
        pts_local = [(p[0] - ego_x, p[1] - ego_y) for p in lane.points]
        min_d = min(math.hypot(px - ox, py - oy) for px, py in pts_local)
        is_turn = float(lane.lane_type in ("turn_left", "turn_right"))
        is_side = float(lane.lane_type in ("bike", "shoulder"))
        ranked_lanes.append((min_d, pts_local, is_turn, is_side))
    ranked_lanes.sort(key=lambda item: item[0])

    for p_idx, (_, pts_local, is_turn, is_side) in enumerate(ranked_lanes[:P_LANES]):
        n_src = len(pts_local)
        sample_idx = np.linspace(0, n_src - 1, S_LANE_PTS + 1, dtype=int)
        sampled = [pts_local[k] for k in sample_idx]
        for s_idx in range(S_LANE_PTS):
            x0, y0 = _world_to_agent(sampled[s_idx][0], sampled[s_idx][1], ox, oy, cos_y, sin_y)
            x1, y1 = _world_to_agent(sampled[s_idx + 1][0], sampled[s_idx + 1][1], ox, oy, cos_y, sin_y)
            map_arr[p_idx, s_idx] = [x0, y0, x1 - x0, y1 - y0, is_turn, is_side]

    return hist_arr, nb_arr, map_arr


def decode_agent_forecast(
    target: OrientedBox3D,
    mode_logits: np.ndarray,
    trajectories: np.ndarray,
    stds: np.ndarray,
    nms_dist_m: float = 0.8,
) -> AgentForecast:
    """Transform agent-centric GMM predictions back to ego coordinates with mode NMS."""
    logits = mode_logits - np.max(mode_logits)
    probs = np.exp(logits)
    probs = probs / max(float(probs.sum()), 1e-9)

    yaw = agent_heading(target)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    order = np.argsort(-probs)
    kept: list[tuple[float, np.ndarray, np.ndarray]] = []
    for idx in order:
        p = float(probs[idx])
        traj = trajectories[idx]  # (T, 2)
        sd = stds[idx]  # (T, 2)
        end_pt = traj[-1]
        merged = False
        for k_i, (kp, ktraj, ksd) in enumerate(kept):
            if float(np.linalg.norm(end_pt - ktraj[-1])) < nms_dist_m:
                kept[k_i] = (kp + p, ktraj, ksd)
                merged = True
                break
        if not merged:
            kept.append((p, traj, sd))

    # Normalize probabilities and convert to ego frame
    total_p = max(sum(item[0] for item in kept), 1e-9)
    modes: list[TrajectoryMode] = []
    for p, traj, sd in kept:
        world_wps = [
            (
                round(_agent_to_world(float(lx), float(ly), target.x, target.y, cos_y, sin_y)[0], 2),
                round(_agent_to_world(float(lx), float(ly), target.x, target.y, cos_y, sin_y)[1], 2),
            )
            for lx, ly in traj
        ]
        modes.append(
            TrajectoryMode(
                probability=round(p / total_p, 4),
                waypoints=world_wps,
                std_x=[round(float(v), 2) for v in sd[:, 0]],
                std_y=[round(float(v), 2) for v in sd[:, 1]],
            )
        )

    return AgentForecast(
        track_id=target.track_id or "unknown",
        agent_class=target.agent_class,
        modes=modes,
    )
