"""Road and pedestrian rules shared by the planner and the evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wayframe.schema import AgentClass, HDMap, OrientedBox3D

LANE_HALF_WIDTH_M = 2.0
DRIVABLE_LANE_TYPES = ("driving", "turn_left", "turn_right")
# Gap kept between the side of the car and a person's path when deciding who goes first
PEDESTRIAN_SIDE_GAP_M = 1.0
PEDESTRIAN_FRONT_GAP_M = 1.0
COMFORT_BRAKE_MPS2 = 4.0


@dataclass(frozen=True)
class RoadModel:
    """Drivable lane segments in the ego frame (ego at the origin, facing +x)."""

    starts: np.ndarray  # (S, 2)
    ends: np.ndarray  # (S, 2)
    oncoming: np.ndarray  # (S,) lane runs against the ego direction
    speed_limit_mps: float

    @classmethod
    def from_map(cls, hd_map: HDMap | None, ego_pose: OrientedBox3D) -> RoadModel | None:
        """Bike lanes and shoulders do not count as drivable."""
        starts, ends, limits = [], [], []
        for lane in hd_map.lanes if hd_map else []:
            if lane.lane_type not in DRIVABLE_LANE_TYPES or len(lane.points) < 2:
                continue
            pts = _drop_collinear(
                np.array([(p[0] - ego_pose.x, p[1] - ego_pose.y) for p in lane.points])
            )
            starts.append(pts[:-1])
            ends.append(pts[1:])
            limits.append(np.full(len(pts) - 1, lane.speed_limit_mps))
        if not starts:
            return None
        a, b, limit = np.vstack(starts), np.vstack(ends), np.concatenate(limits)
        near = _segment_distance(np.zeros((1, 2)), a, b)[0] < 150.0
        if not near.any():
            return None
        a, b, limit = a[near], b[near], limit[near]
        direction = (b - a) / np.maximum(np.linalg.norm(b - a, axis=1, keepdims=True), 1e-6)
        along = direction[:, 0] > 0.7
        dist = _segment_distance(np.zeros((1, 2)), a, b)[0]
        own = np.where(along, dist, np.inf)
        speed_limit = float(limit[int(np.argmin(own))]) if along.any() else float("inf")
        return cls(a, b, direction[:, 0] < -0.7, speed_limit)

    def off_road_m(self, xs: np.ndarray, ys: np.ndarray, half_width: float) -> np.ndarray:
        """How far (m) either side of the car is outside every drivable lane, per step."""
        worst = np.zeros(len(xs))
        for side in (-half_width, half_width):
            dist = _segment_distance(np.column_stack([xs, ys + side]), self.starts, self.ends)
            worst = np.maximum(worst, dist.min(axis=1) - LANE_HALF_WIDTH_M)
        return np.maximum(worst, 0.0)

    def in_oncoming(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Whether the car's centre is closest to a lane that runs the other way, per step."""
        dist = _segment_distance(np.column_stack([xs, ys]), self.starts, self.ends)
        return self.oncoming[np.argmin(dist, axis=1)]


def _drop_collinear(pts: np.ndarray, tol: float = 1e-3) -> np.ndarray:
    """Keep only the points where a polyline bends: a straight lane becomes one segment."""
    a, b = pts[1:-1] - pts[:-2], pts[2:] - pts[1:-1]
    bend = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    size = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)
    return pts[np.concatenate([[True], bend / size > tol, [True]])]


def _segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance (P, S) from each point to each segment."""
    abx, aby = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    apx, apy = points[:, :1] - a[:, 0], points[:, 1:] - a[:, 1]
    t = np.clip((apx * abx + apy * aby) / np.maximum(abx * abx + aby * aby, 1e-9), 0.0, 1.0)
    return np.hypot(apx - t * abx, apy - t * aby)


def fails_to_yield(
    xs: np.ndarray,
    ys: np.ndarray,
    v0: float,
    ped_path: np.ndarray,
    ped_half_m: float,
    ego_half: tuple[float, float],
) -> np.ndarray:
    """Which of the car's paths, (C, T) or a single (T,), go ahead of a person who is in, or about to enter, them.

    The car must stay behind the person until they are clear. It is excused only when it could not
    have stopped short of them with comfortable braking.
    """
    xs, ys = np.atleast_2d(xs), np.atleast_2d(ys)
    side = ego_half[1] + ped_half_m + PEDESTRIAN_SIDE_GAP_M
    front = ego_half[0] + ped_half_m + PEDESTRIAN_FRONT_GAP_M
    ped_x, ped_y = ped_path[:, 0], ped_path[:, 1]
    # Where the car's own path is when level with the person
    lane_y = np.stack([np.interp(ped_x, x, y, left=0.0, right=float(y[-1])) for x, y in zip(xs, ys)])
    in_path = np.abs(ped_y - lane_y) < side
    gap = np.where(in_path, ped_x, np.inf).min(axis=1) - front
    could_stop = gap >= v0 * v0 / (2.0 * COMFORT_BRAKE_MPS2)
    # Only steps up to the last one with the person in the way count
    until_clear = np.cumsum(in_path[:, ::-1], axis=1)[:, ::-1] > 0
    ahead = (until_clear & (xs > ped_x - front)).any(axis=1)
    return in_path.any(axis=1) & could_stop & ahead


def is_pedestrian(cls: AgentClass) -> bool:
    return cls == AgentClass.PEDESTRIAN
