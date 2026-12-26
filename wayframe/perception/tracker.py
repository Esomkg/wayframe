"""AB3DMOT-style 3D Multi-Object Tracker: 3D Kalman Filter + Hungarian GIoU association."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from wayframe.schema import AgentClass, OrientedBox3D

INITIAL_SPEED_VAR = 150.0  # (m/s)^2
POSITION_NOISE_VAR = 0.04  # m^2, about 0.2 m of box-centre jitter


def wrap_angle(theta: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return float((theta + math.pi) % (2.0 * math.pi) - math.pi)


def _box_corners_bev(box: OrientedBox3D) -> np.ndarray:
    """Return 4x2 counter-clockwise BEV corners of an OrientedBox3D."""
    hl = 0.5 * box.length
    hw = 0.5 * box.width
    local = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]], dtype=np.float64)
    c, s = math.cos(box.yaw), math.sin(box.yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([box.x, box.y], dtype=np.float64)


def _polygon_area(poly: list[tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    area = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def _clip_polygon(
    subject: list[tuple[float, float]], clip: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman convex polygon clipping (CCW polygons)."""
    output = list(subject)
    for i in range(len(clip)):
        if not output:
            return []
        cp1 = clip[i]
        cp2 = clip[(i + 1) % len(clip)]
        inp = output
        output = []
        s = inp[-1]
        for e in inp:
            def inside(p: tuple[float, float]) -> bool:
                return (cp2[0] - cp1[0]) * (p[1] - cp1[1]) - (cp2[1] - cp1[1]) * (p[0] - cp1[0]) >= -1e-9

            def intersect(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
                dc = (cp1[0] - cp2[0], cp1[1] - cp2[1])
                dp = (a[0] - b[0], a[1] - b[1])
                n1 = cp1[0] * cp2[1] - cp1[1] * cp2[0]
                n2 = a[0] * b[1] - a[1] * b[0]
                denom = dc[0] * dp[1] - dc[1] * dp[0]
                if abs(denom) < 1e-12:
                    return b
                return ((n1 * dp[0] - n2 * dc[0]) / denom, (n1 * dp[1] - n2 * dc[1]) / denom)

            if inside(e):
                if not inside(s):
                    output.append(intersect(s, e))
                output.append(e)
            elif inside(s):
                output.append(intersect(s, e))
            s = e
    return output


def bev_iou_oriented(box_a: OrientedBox3D, box_b: OrientedBox3D) -> float:
    """Exact 2D Bird's-Eye-View oriented bounding box IoU."""
    c_a = _box_corners_bev(box_a)
    c_b = _box_corners_bev(box_b)
    poly_a = [(float(p[0]), float(p[1])) for p in c_a]
    poly_b = [(float(p[0]), float(p[1])) for p in c_b]
    inter = _polygon_area(_clip_polygon(poly_a, poly_b))
    area_a = box_a.length * box_a.width
    area_b = box_b.length * box_b.width
    union = area_a + area_b - inter
    return float(inter / max(union, 1e-9))


def bev_giou_oriented(box_a: OrientedBox3D, box_b: OrientedBox3D) -> float:
    """Generalized BEV IoU in [-1, 1] using axis-aligned hull enclosure."""
    c_a = _box_corners_bev(box_a)
    c_b = _box_corners_bev(box_b)
    poly_a = [(float(p[0]), float(p[1])) for p in c_a]
    poly_b = [(float(p[0]), float(p[1])) for p in c_b]
    inter = _polygon_area(_clip_polygon(poly_a, poly_b))
    area_a = box_a.length * box_a.width
    area_b = box_b.length * box_b.width
    union = max(area_a + area_b - inter, 1e-9)
    iou = inter / union
    all_pts = np.vstack([c_a, c_b])
    hull_w = float(all_pts[:, 0].max() - all_pts[:, 0].min())
    hull_h = float(all_pts[:, 1].max() - all_pts[:, 1].min())
    enclosing = max(hull_w * hull_h, union)
    return float(iou - (enclosing - union) / enclosing)


class KalmanBoxTrack:
    """Constant-velocity 3D bounding-box Kalman Filter track.

    State vector x (9-d): [x, y, z, yaw, l, w, h, vx, vy]
    Measurement z (7-d):  [x, y, z, yaw, l, w, h]
    """

    def __init__(self, track_id: str, box: OrientedBox3D, dt: float = 0.1) -> None:
        self.track_id = track_id
        self.agent_class: AgentClass = box.agent_class
        self.confidence: float = box.confidence
        self.dt = dt
        self.hits = 1
        self.age = 0
        self.time_since_update = 0

        self.x = np.array(
            [box.x, box.y, box.z, box.yaw, box.length, box.width, box.height, box.vx, box.vy],
            dtype=np.float64,
        )
        # A new track has no velocity measurement yet: allow for motorway speeds, not just walking pace
        self.P = np.diag([0.5, 0.5, 0.3, 0.2, 0.3, 0.3, 0.3, INITIAL_SPEED_VAR, INITIAL_SPEED_VAR])
        self.F = np.eye(9, dtype=np.float64)
        self.F[0, 7] = dt
        self.F[1, 8] = dt
        self.H = np.zeros((7, 9), dtype=np.float64)
        self.H[:7, :7] = np.eye(7, dtype=np.float64)
        self.Q = np.diag([0.08, 0.08, 0.02, 0.03, 0.01, 0.01, 0.01, 0.8, 0.8])
        self.R = np.diag([POSITION_NOISE_VAR, POSITION_NOISE_VAR, 0.15, 0.15, 0.2, 0.2, 0.15])

    def predict(self) -> OrientedBox3D:
        self.x = self.F @ self.x
        self.x[3] = wrap_angle(float(self.x[3]))
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return self.to_box()

    def update(self, box: OrientedBox3D) -> None:
        z = np.array(
            [box.x, box.y, box.z, box.yaw, box.length, box.width, box.height], dtype=np.float64
        )
        # Resolve 180-deg PCA yaw ambiguity by aligning measurement yaw to track yaw
        diff = wrap_angle(float(z[3] - self.x[3]))
        if abs(diff) > math.pi / 2:
            z[3] = wrap_angle(float(z[3] + math.pi))
        y = z - (self.H @ self.x)
        y[3] = wrap_angle(float(y[3]))

        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[3] = wrap_angle(float(self.x[3]))
        eye = np.eye(9, dtype=np.float64)
        self.P = (eye - K @ self.H) @ self.P

        self.agent_class = box.agent_class
        self.confidence = box.confidence
        self.hits += 1
        self.time_since_update = 0

    def to_box(self) -> OrientedBox3D:
        return OrientedBox3D(
            x=round(float(self.x[0]), 3),
            y=round(float(self.x[1]), 3),
            z=round(float(self.x[2]), 3),
            length=round(float(max(self.x[4], 0.4)), 3),
            width=round(float(max(self.x[5], 0.4)), 3),
            height=round(float(max(self.x[6], 0.4)), 3),
            yaw=round(float(self.x[3]), 4),
            vx=round(float(self.x[7]), 3),
            vy=round(float(self.x[8]), 3),
            agent_class=self.agent_class,
            confidence=round(float(self.confidence), 3),
            track_id=self.track_id,
        )


class AB3DMOTTracker:
    """3D Multi-Object Tracker using Kalman filtering and Hungarian GIoU/distance matching."""

    def __init__(
        self,
        dt: float = 0.1,
        max_age: int = 3,
        min_hits: int = 2,
        max_center_dist: float = 4.0,
        coast_min_hits: int = 4,
        max_hidden_age: int = 25,
    ) -> None:
        self.dt = dt
        self.max_age = max_age
        self.min_hits = min_hits
        self.max_center_dist = max_center_dist
        self.coast_min_hits = coast_min_hits
        self.max_hidden_age = max_hidden_age
        self._next_id = 1
        self._tracks: list[KalmanBoxTrack] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks = []

    def _is_hidden(self, track: KalmanBoxTrack, detections: list[OrientedBox3D]) -> bool:
        """True if a slow, established agent sits inside a larger detection.

        Two agents side by side can merge into one blob. The smaller one is still there, so it must
        not be forgotten until the blob moves away from it.
        """
        box = track.to_box()
        if track.hits < self.coast_min_hits or math.hypot(box.vx, box.vy) > 2.5:
            return False
        area = box.length * box.width
        for det in detections:
            det_area = det.length * det.width
            if det_area <= 1.5 * area or math.hypot(det.x - box.x, det.y - box.y) > 8.0:
                continue
            iou = bev_iou_oriented(box, det)
            if iou * (area + det_area) / (1.0 + iou) > 0.4 * area:
                return True
        return False

    def step(self, detections: list[OrientedBox3D]) -> list[OrientedBox3D]:
        """Predict existing tracks, associate detections via Hungarian algorithm, and update."""
        predicted = [t.predict() for t in self._tracks]

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        if predicted and detections:
            cost = np.full((len(predicted), len(detections)), 1e3, dtype=np.float64)
            for i, pbox in enumerate(predicted):
                for j, dbox in enumerate(detections):
                    dist = math.hypot(pbox.x - dbox.x, pbox.y - dbox.y)
                    if dist <= self.max_center_dist:
                        giou = bev_giou_oriented(pbox, dbox)
                        cost[i, j] = 0.65 * (dist / self.max_center_dist) + 0.35 * (1.0 - giou)

            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < 1.25:
                    self._tracks[r].update(detections[c])
                    matched_tracks.add(int(r))
                    matched_dets.add(int(c))

        # Spawn new tracks for unmatched detections
        for j, dbox in enumerate(detections):
            if j not in matched_dets:
                tid = f"trk-{self._next_id:03d}"
                self._next_id += 1
                self._tracks.append(KalmanBoxTrack(tid, dbox, dt=self.dt))

        # Prune dead tracks
        self._tracks = [
            t
            for t in self._tracks
            if t.time_since_update <= self.max_age
            or (t.time_since_update <= self.max_hidden_age and self._is_hidden(t, detections))
        ]

        # Return confirmed tracks (or all tracks on initial frame warm-up)
        return [
            t.to_box()
            for t in self._tracks
            if (t.time_since_update == 0 and (t.hits >= self.min_hits or t.age <= 1))
            # An established agent that is briefly hidden is still there: report its predicted box
            or (t.time_since_update > 0 and t.hits >= self.coast_min_hits)
        ]
