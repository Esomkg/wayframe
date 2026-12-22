"""Core 3D spatial, perception, forecasting, and planning schemas."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class AgentClass(str, Enum):
    EGO = "ego"
    VEHICLE = "vehicle"
    PEDESTRIAN = "pedestrian"
    CYCLIST = "cyclist"
    BARRIER = "barrier"


class OrientedBox3D(BaseModel):
    """3D oriented bounding box in ego-local or world coordinates (meters, radians)."""

    x: float
    y: float
    z: float
    length: float
    width: float
    height: float
    yaw: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    agent_class: AgentClass = AgentClass.VEHICLE
    confidence: float = 1.0
    track_id: str | None = None


class TrajectoryMode(BaseModel):
    """Single mode of a multi-modal Gaussian Mixture (GMM) future trajectory."""

    probability: float = Field(ge=0.0, le=1.0)
    waypoints: list[tuple[float, float]]
    std_x: list[float]
    std_y: list[float]


class AgentForecast(BaseModel):
    """6-mode probabilistic future motion forecast for a tracked agent."""

    track_id: str
    agent_class: AgentClass
    modes: list[TrajectoryMode]


class LanePolyline(BaseModel):
    """HD map lane centerline polyline."""

    lane_id: str
    lane_type: Literal["driving", "turn_left", "turn_right", "bike", "shoulder"] = "driving"
    points: list[tuple[float, float, float]]
    speed_limit_mps: float = 13.4


class Crosswalk(BaseModel):
    """HD map crosswalk polygon."""

    crosswalk_id: str
    polygon: list[tuple[float, float]]


class HDMap(BaseModel):
    """High-definition vector map for a driving scene."""

    lanes: list[LanePolyline] = Field(default_factory=list)
    crosswalks: list[Crosswalk] = Field(default_factory=list)
    stop_lines: list[list[tuple[float, float]]] = Field(default_factory=list)


class CounterfactualObstacle(BaseModel):
    """User-injected 'what-if' obstacle in the 3D scene."""

    obstacle_id: str = Field(min_length=1, max_length=64)
    kind: Literal["jaywalker", "stalled_vehicle", "cut_in", "construction_cone"]
    x: float = Field(ge=-100.0, le=100.0)
    y: float = Field(ge=-60.0, le=60.0)
    vx: float = Field(default=0.0, ge=-40.0, le=40.0)
    vy: float = Field(default=0.0, ge=-40.0, le=40.0)
    yaw: float = 0.0
    length: float | None = Field(default=None, gt=0.0, le=20.0)
    width: float | None = Field(default=None, gt=0.0, le=6.0)
    height: float | None = Field(default=None, gt=0.0, le=6.0)


class PlannedTrajectory(BaseModel):
    """Ego trajectory candidate produced by the Frenet/MPC replanner."""

    waypoints: list[tuple[float, float, float]]  # (x, y, speed_mps)
    lateral_offset_m: float
    target_speed_mps: float
    min_ttc_s: float
    min_clearance_m: float
    max_jerk_mps3: float
    action: Literal["cruise", "yield", "nudge_left", "nudge_right", "emergency_brake"]
    is_safe: bool
    cost: float


class SceneFrame(BaseModel):
    """Single 10 Hz sensor & perception frame."""

    frame_idx: int
    timestamp_s: float
    ego_pose: OrientedBox3D
    # Each point: [x, y, z, intensity (0..1), semantic_id (0=ground,1=veh,2=ped,3=cyc,4=env,5=barrier)]
    lidar_points: list[list[float]] = Field(default_factory=list)
    gt_boxes: list[OrientedBox3D] = Field(default_factory=list)
    detected_boxes: list[OrientedBox3D] = Field(default_factory=list)
    tracked_boxes: list[OrientedBox3D] = Field(default_factory=list)


class DrivingScene(BaseModel):
    """Complete multi-frame driving scenario with HD map."""

    scene_id: str
    name: str
    description: str
    city: str = "San Francisco"
    dt_s: float = 0.1
    hd_map: HDMap
    frames: list[SceneFrame]
