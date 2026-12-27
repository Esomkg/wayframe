"""Driving scene library: nuScenes .pcd.bin importer + 4 realistic 3D urban scenarios."""

from __future__ import annotations

import gzip
import json
import math
import os
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np

from wayframe.schema import (
    AgentClass,
    Crosswalk,
    DrivingScene,
    HDMap,
    LanePolyline,
    OrientedBox3D,
    SceneFrame,
)


def load_nuscenes_pcd_bin(path: str | Path) -> np.ndarray:
    """Load a nuScenes binary LiDAR sweep (.pcd.bin: float32 x, y, z, intensity, ring_index)."""
    raw = np.fromfile(str(path), dtype=np.float32)
    if raw.size % 5 != 0:
        raise ValueError(f"Expected multiple of 5 float32 values in {path}, got {raw.size}")
    pts = raw.reshape(-1, 5)
    # Normalize intensity from [0, 255] to [0, 1] and zero semantic channel placeholder
    out = np.zeros((len(pts), 5), dtype=np.float32)
    out[:, :3] = pts[:, :3]
    out[:, 3] = np.clip(pts[:, 3] / 255.0, 0.0, 1.0)
    out[:, 4] = 0.0
    return out


def _sample_box_lidar(box: OrientedBox3D, rng: np.random.Generator, n_pts: int) -> np.ndarray:
    """Sample realistic LiDAR surface hits on the visible faces of a 3D bounding box."""
    sem_map = {
        AgentClass.VEHICLE: 1.0,
        AgentClass.PEDESTRIAN: 2.0,
        AgentClass.CYCLIST: 3.0,
        AgentClass.BARRIER: 5.0,
        AgentClass.EGO: 1.0,
    }
    sem = sem_map.get(box.agent_class, 1.0)
    hl, hw, hh = 0.5 * box.length, 0.5 * box.width, 0.5 * box.height

    # Sample points on box faces (sides + roof) for realistic LiDAR silhouette
    u = rng.uniform(-1.0, 1.0, size=n_pts)
    v = rng.uniform(-1.0, 1.0, size=n_pts)
    face = rng.integers(0, 5, size=n_pts)

    lx = np.where(face == 0, hl, np.where(face == 1, -hl, u * hl))
    ly = np.where(face == 2, hw, np.where(face == 3, -hw, v * hw))
    lz = np.where(face == 4, hh, rng.uniform(-hh + 0.08, hh, size=n_pts))

    # Sensor measurement noise (~2.5 cm)
    lx += rng.normal(0.0, 0.025, size=n_pts)
    ly += rng.normal(0.0, 0.025, size=n_pts)
    lz += rng.normal(0.0, 0.02, size=n_pts)

    c, s = math.cos(box.yaw), math.sin(box.yaw)
    wx = box.x + lx * c - ly * s
    wy = box.y + lx * s + ly * c
    wz = box.z + lz
    intensity = np.clip(rng.normal(0.72 if sem == 1.0 else 0.55, 0.12, size=n_pts), 0.1, 1.0)
    semantic = np.full(n_pts, sem, dtype=np.float32)
    return np.column_stack([wx, wy, wz, intensity, semantic]).astype(np.float32)


def _sample_ground_and_environment(
    ego_x: float,
    ego_y: float,
    rng: np.random.Generator,
    n_ground_rings: int = 18,
    pts_per_ring: int = 72,
) -> np.ndarray:
    """Generate concentric 32-beam style LiDAR ground rings + urban curb/building returns."""
    chunks: list[np.ndarray] = []
    # Concentric ground rings centered on ego
    radii = np.geomspace(3.0, 48.0, n_ground_rings)
    for r in radii:
        angles = np.linspace(0.0, 2.0 * math.pi, pts_per_ring, endpoint=False) + rng.uniform(
            0.0, 0.04, size=pts_per_ring
        )
        gx = ego_x + r * np.cos(angles)
        gy = ego_y + r * np.sin(angles)
        gz = rng.normal(0.0, 0.025, size=pts_per_ring)
        inten = np.clip(0.28 + 0.12 * np.exp(-r / 20.0) + rng.normal(0.0, 0.04, pts_per_ring), 0.05, 0.65)
        sem = np.zeros(pts_per_ring, dtype=np.float32)
        chunks.append(np.column_stack([gx, gy, gz, inten, sem]))

    # Urban building facades / curbs flanking the corridor at y = +/- 18m..24m
    for side in (-1.0, 1.0):
        n_env = 140
        ex = ego_x + rng.uniform(-35.0, 45.0, size=n_env)
        ey = side * rng.uniform(16.0, 23.0, size=n_env)
        ez = rng.uniform(0.2, 4.5, size=n_env)
        inten = rng.uniform(0.35, 0.75, size=n_env)
        sem = np.full(n_env, 4.0, dtype=np.float32)
        chunks.append(np.column_stack([ex, ey, ez, inten, sem]))

    return np.vstack(chunks).astype(np.float32)


def _line_points(x0: float, y0: float, x1: float, y1: float, n: int = 22) -> list[tuple[float, float, float]]:
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    return [(round(float(x), 2), round(float(y), 2), 0.02) for x, y in zip(xs, ys)]


def _arc_points(
    cx: float, cy: float, r: float, a0: float, a1: float, n: int = 18
) -> list[tuple[float, float, float]]:
    angs = np.linspace(a0, a1, n)
    return [
        (round(float(cx + r * math.cos(a)), 2), round(float(cy + r * math.sin(a)), 2), 0.02)
        for a in angs
    ]


# Scripted (ego, agents) motion of each named scene, so evaluation can read true positions past the last frame
_SCENE_SCRIPTS: dict[str, Callable[[float], tuple[OrientedBox3D, list[OrientedBox3D]]]] = {}


def build_scene(
    scene_id: str,
    name: str,
    description: str,
    city: str,
    hd_map: HDMap,
    agent_fn,
    n_frames: int = 40,
    dt_s: float = 0.1,
    seed: int = 42,
) -> DrivingScene:
    # Imported here because these need SciPy, which the deployed API does not ship
    from wayframe.perception.lidar import run_lidar_perception
    from wayframe.perception.tracker import AB3DMOTTracker

    rng = np.random.default_rng(seed)
    tracker = AB3DMOTTracker(dt=dt_s, max_age=6, min_hits=1)
    frames: list[SceneFrame] = []

    for f in range(n_frames):
        t = round(f * dt_s, 2)
        ego, gt_agents = agent_fn(t)

        # Generate LiDAR sweep in ego-local coordinates (centered at ego x,y=0,0 for perception)
        ground_env = _sample_ground_and_environment(0.0, 0.0, rng)
        agent_clouds = []
        gt_local: list[OrientedBox3D] = []
        for ag in gt_agents:
            rel = ag.model_copy(
                update={
                    "x": round(ag.x - ego.x, 3),
                    "y": round(ag.y - ego.y, 3),
                }
            )
            gt_local.append(rel)
            n_pts = 95 if ag.agent_class == AgentClass.VEHICLE else (45 if ag.agent_class == AgentClass.CYCLIST else 32)
            agent_clouds.append(_sample_box_lidar(rel, rng, n_pts=n_pts))

        cloud = np.vstack([ground_env, *agent_clouds]) if agent_clouds else ground_env
        detected, _ = run_lidar_perception(cloud, voxel_size=0.2, seed=seed + f)
        # Track in world coordinates so Kalman velocity estimates true world velocity (no ego double-counting)
        detected_world = [
            b.model_copy(update={"x": round(b.x + ego.x, 3), "y": round(b.y + ego.y, 3)})
            for b in detected
        ]
        tracked_world = tracker.step(detected_world)
        tracked = [
            b.model_copy(update={"x": round(b.x - ego.x, 3), "y": round(b.y - ego.y, 3)})
            for b in tracked_world
        ]

        # Downsample point cloud slightly for fast JSON/WebGL transport (~1.8k pts/frame)
        stride_idx = np.linspace(0, len(cloud) - 1, min(len(cloud), 1850), dtype=int)
        pts_list = np.round(cloud[stride_idx].astype(np.float64), 2).tolist()

        frames.append(
            SceneFrame(
                frame_idx=f,
                timestamp_s=t,
                ego_pose=ego,
                lidar_points=pts_list,
                gt_boxes=gt_local,
                detected_boxes=detected,
                tracked_boxes=tracked,
            )
        )

    return DrivingScene(
        scene_id=scene_id,
        name=name,
        description=description,
        city=city,
        dt_s=dt_s,
        hd_map=hd_map,
        frames=frames,
    )


def _left_turn_pose(travelled: float, speed: float) -> tuple[float, float, float, float]:
    """Pose of the SF left-turner after `travelled` metres: wb lane, then the turn arc, then sb-main."""
    start_x, lane_y, arc_x, radius = 32.0, 5.4, 23.4, 7.4
    approach, arc_len = start_x - arc_x, radius * math.pi / 2
    if travelled <= approach:
        return start_x - travelled, lane_y, math.pi, speed
    if travelled <= approach + arc_len:
        ang = (travelled - approach) / radius
        x, y = arc_x - radius * math.sin(ang), lane_y - radius * (1.0 - math.cos(ang))
        return x, y, math.pi + ang, speed
    return arc_x - radius, lane_y - radius - (travelled - approach - arc_len), 1.5 * math.pi, speed


def _scene_sf_intersection() -> DrivingScene:
    hd_map = HDMap(
        lanes=[
            LanePolyline(lane_id="eb-right", lane_type="driving", points=_line_points(-40, -1.8, 60, -1.8)),
            LanePolyline(lane_id="eb-left", lane_type="driving", points=_line_points(-40, 1.8, 60, 1.8)),
            LanePolyline(lane_id="wb-right", lane_type="driving", points=_line_points(60, 5.4, -40, 5.4)),
            LanePolyline(lane_id="wb-left-turn", lane_type="turn_left", points=_arc_points(23.4, -2.0, 7.4, math.pi / 2, math.pi)),
            LanePolyline(lane_id="nb-main", lane_type="driving", points=_line_points(20, -35, 20, 35)),
            LanePolyline(lane_id="sb-main", lane_type="driving", points=_line_points(16, 35, 16, -35)),
            LanePolyline(lane_id="eb-bike", lane_type="bike", points=_line_points(-40, -4.4, 60, -4.4), speed_limit_mps=7.0),
        ],
        crosswalks=[
            Crosswalk(crosswalk_id="cw-west", polygon=[(10.0, -6.5), (13.0, -6.5), (13.0, 8.0), (10.0, 8.0)]),
            Crosswalk(crosswalk_id="cw-east", polygon=[(23.0, -6.5), (26.0, -6.5), (26.0, 8.0), (23.0, 8.0)]),
        ],
        stop_lines=[[(9.5, -3.6), (9.5, 3.6)], [(26.5, 3.6), (26.5, 7.2)]],
    )

    def agents_at(t: float):
        ego = OrientedBox3D(
            x=round(t * 7.2, 3), y=-1.8, z=0.85, length=4.6, width=1.95, height=1.65,
            yaw=0.0, vx=7.2, vy=0.0, agent_class=AgentClass.EGO, track_id="ego",
        )
        # Unprotected left-turning oncoming SUV: follows the wb-left-turn lane onto sb-main
        suv_x, suv_y, suv_yaw, suv_v = _left_turn_pose(6.6 * t - 0.2 * t * t, 6.6 - 0.4 * t)
        agents = [
            OrientedBox3D(
                x=round(15.0 + t * 8.1, 3), y=-1.8, z=0.78, length=4.5, width=1.9, height=1.5,
                yaw=0.0, vx=8.1, vy=0.0, agent_class=AgentClass.VEHICLE, track_id="gt-lead",
            ),
            OrientedBox3D(
                x=round(suv_x, 3), y=round(suv_y, 3), z=0.9, length=4.8, width=2.05, height=1.8,
                yaw=round(suv_yaw, 4), vx=round(suv_v * math.cos(suv_yaw), 3), vy=round(suv_v * math.sin(suv_yaw), 3),
                agent_class=AgentClass.VEHICLE, track_id="gt-left-turn",
            ),
            OrientedBox3D(
                x=round(8.0 + t * 4.6, 3), y=-4.4, z=0.85, length=1.8, width=0.7, height=1.6,
                yaw=0.0, vx=4.6, vy=0.0, agent_class=AgentClass.CYCLIST, track_id="gt-cyclist",
            ),
            OrientedBox3D(
                x=12.6, y=round(-7.8 + t * 1.45, 3), z=0.88, length=0.65, width=0.65, height=1.75,
                yaw=round(math.pi / 2, 4), vx=0.0, vy=1.45, agent_class=AgentClass.PEDESTRIAN, track_id="gt-ped-1",
            ),
            OrientedBox3D(
                x=round(54.0 - t * 9.5, 3), y=5.4, z=0.8, length=4.4, width=1.85, height=1.5,
                yaw=round(math.pi, 4), vx=-9.5, vy=0.0, agent_class=AgentClass.VEHICLE, track_id="gt-oncoming",
            ),
        ]
        return ego, agents

    _SCENE_SCRIPTS["sf-market-intersection"] = agents_at
    return build_scene(
        scene_id="sf-market-intersection",
        name="SF Market St. Unprotected Left & Crosswalk",
        description="4-way urban intersection with oncoming unprotected left-turn SUV, bike-lane cyclist, and crosswalk pedestrian.",
        city="San Francisco",
        hd_map=hd_map,
        agent_fn=agents_at,
        seed=101,
    )


def _scene_highway_merge() -> DrivingScene:
    hd_map = HDMap(
        lanes=[
            LanePolyline(lane_id="hwy-lane-1", lane_type="driving", points=_line_points(-30, 3.6, 95, 3.6), speed_limit_mps=24.0),
            LanePolyline(lane_id="hwy-lane-2", lane_type="driving", points=_line_points(-30, 0.0, 95, 0.0), speed_limit_mps=24.0),
            LanePolyline(lane_id="hwy-lane-3", lane_type="driving", points=_line_points(-30, -3.6, 95, -3.6), speed_limit_mps=22.0),
            LanePolyline(lane_id="on-ramp", lane_type="turn_left", points=_line_points(-10, -8.5, 55, -3.6), speed_limit_mps=18.0),
        ],
    )

    def agents_at(t: float):
        ego = OrientedBox3D(
            x=round(t * 14.5, 3), y=-3.6, z=0.85, length=4.6, width=1.95, height=1.65,
            yaw=0.0, vx=14.5, vy=0.0, agent_class=AgentClass.EGO, track_id="ego",
        )
        # Merging sedan sliding from on-ramp into ego lane
        merge_y = -7.8 + min(4.2, t * 1.15)
        agents = [
            OrientedBox3D(
                x=round(10.0 + t * 13.8, 3), y=round(merge_y, 3), z=0.78, length=4.5, width=1.9, height=1.5,
                yaw=0.09, vx=13.8, vy=1.15, agent_class=AgentClass.VEHICLE, track_id="gt-merger",
            ),
            OrientedBox3D(
                x=round(24.0 + t * 15.2, 3), y=-3.6, z=0.95, length=5.2, width=2.1, height=1.9,
                yaw=0.0, vx=15.2, vy=0.0, agent_class=AgentClass.VEHICLE, track_id="gt-lead-truck",
            ),
            OrientedBox3D(
                x=round(-6.0 + t * 18.2, 3), y=0.0, z=0.75, length=4.4, width=1.88, height=1.45,
                yaw=0.0, vx=18.2, vy=0.0, agent_class=AgentClass.VEHICLE, track_id="gt-fast-passer",
            ),
            OrientedBox3D(
                x=round(14.0 + t * 16.8, 3), y=3.6, z=0.82, length=4.7, width=1.95, height=1.6,
                yaw=0.0, vx=16.8, vy=0.0, agent_class=AgentClass.VEHICLE, track_id="gt-outer-suv",
            ),
        ]
        return ego, agents

    _SCENE_SCRIPTS["bay-bridge-merge"] = agents_at
    return build_scene(
        scene_id="bay-bridge-merge",
        name="Bay Bridge On-Ramp Cut-In Merge",
        description="High-speed 3-lane highway merge with aggressive on-ramp sedan converging into ego lane and fast traffic in adjacent lane.",
        city="San Francisco",
        hd_map=hd_map,
        agent_fn=agents_at,
        seed=202,
    )


def _scene_mission_crosswalk() -> DrivingScene:
    hd_map = HDMap(
        lanes=[
            LanePolyline(lane_id="mission-eb", lane_type="driving", points=_line_points(-30, -1.8, 70, -1.8), speed_limit_mps=11.0),
            LanePolyline(lane_id="mission-wb", lane_type="driving", points=_line_points(70, 1.8, -30, 1.8), speed_limit_mps=11.0),
            LanePolyline(lane_id="mission-park", lane_type="shoulder", points=_line_points(-30, -4.6, 70, -4.6), speed_limit_mps=0.0),
        ],
        crosswalks=[
            Crosswalk(crosswalk_id="cw-mid", polygon=[(18.0, -5.5), (22.0, -5.5), (22.0, 4.5), (18.0, 4.5)]),
        ],
        stop_lines=[[(17.0, -3.5), (17.0, 0.0)]],
    )

    def agents_at(t: float):
        ego = OrientedBox3D(
            x=round(t * 6.5, 3), y=-1.8, z=0.85, length=4.6, width=1.95, height=1.65,
            yaw=0.0, vx=6.5, vy=0.0, agent_class=AgentClass.EGO, track_id="ego",
        )
        agents = [
            OrientedBox3D(
                x=15.0, y=-4.6, z=1.15, length=5.6, width=2.15, height=2.3,
                yaw=0.0, vx=0.0, vy=0.0, agent_class=AgentClass.VEHICLE, track_id="gt-parked-van",
            ),
            OrientedBox3D(
                x=19.8, y=round(-5.2 + t * 1.65, 3), z=0.88, length=0.65, width=0.65, height=1.75,
                yaw=round(math.pi / 2, 4), vx=0.0, vy=1.65, agent_class=AgentClass.PEDESTRIAN, track_id="gt-jaywalker",
            ),
            OrientedBox3D(
                x=21.2, y=round(5.5 - t * 1.35, 3), z=0.85, length=0.65, width=0.65, height=1.7,
                yaw=round(-math.pi / 2, 4), vx=0.0, vy=-1.35, agent_class=AgentClass.PEDESTRIAN, track_id="gt-ped-2",
            ),
            OrientedBox3D(
                x=round(30.0 - t * 7.8, 3), y=1.8, z=0.8, length=4.5, width=1.9, height=1.55,
                yaw=round(math.pi, 4), vx=-7.8, vy=0.0, agent_class=AgentClass.VEHICLE, track_id="gt-oncoming-sedan",
            ),
        ]
        return ego, agents

    _SCENE_SCRIPTS["mission-crosswalk"] = agents_at
    return build_scene(
        scene_id="mission-crosswalk",
        name="Mission Corridor Occluded Crosswalk",
        description="Dense urban street with a parked delivery van occluding a pedestrian stepping briskly into the crosswalk.",
        city="San Francisco",
        hd_map=hd_map,
        agent_fn=agents_at,
        seed=303,
    )


def _scene_construction_zone() -> DrivingScene:
    hd_map = HDMap(
        lanes=[
            LanePolyline(lane_id="soma-right", lane_type="driving", points=_line_points(-30, -1.8, 70, -1.8), speed_limit_mps=11.0),
            LanePolyline(lane_id="soma-left", lane_type="driving", points=_line_points(-30, 1.8, 70, 1.8), speed_limit_mps=11.0),
        ],
    )

    def agents_at(t: float):
        ego = OrientedBox3D(
            x=round(t * 7.0, 3), y=-1.8, z=0.85, length=4.6, width=1.95, height=1.65,
            yaw=0.0, vx=7.0, vy=0.0, agent_class=AgentClass.EGO, track_id="ego",
        )
        agents = [
            OrientedBox3D(
                x=25.5, y=-1.8, z=0.65, length=2.1, width=0.85, height=1.2,
                yaw=0.0, vx=0.0, vy=0.0, agent_class=AgentClass.BARRIER, track_id="gt-barrier-1",
            ),
            OrientedBox3D(
                x=30.5, y=-1.8, z=0.65, length=2.1, width=0.85, height=1.2,
                yaw=0.0, vx=0.0, vy=0.0, agent_class=AgentClass.BARRIER, track_id="gt-barrier-2",
            ),
            OrientedBox3D(
                x=round(24.0 + t * 9.2, 3), y=1.8, z=0.85, length=4.7, width=1.98, height=1.7,
                yaw=0.0, vx=9.2, vy=0.0, agent_class=AgentClass.VEHICLE, track_id="gt-adjacent-suv",
            ),
            OrientedBox3D(
                x=round(16.0 + t * 5.0, 3), y=round(-1.8 + min(3.6, max(0.0, (t - 0.5) * 1.4)), 3),
                z=0.78, length=4.4, width=1.88, height=1.5, yaw=0.14, vx=5.0, vy=1.4,
                agent_class=AgentClass.VEHICLE, track_id="gt-merging-sedan",
            ),
        ]
        return ego, agents

    _SCENE_SCRIPTS["soma-construction-zone"] = agents_at
    return build_scene(
        scene_id="soma-construction-zone",
        name="SoMa Construction Lane Drop & Zipper Merge",
        description="Right lane closed by Jersey barriers requiring a safe lateral nudge around barriers while coordinating with left-lane traffic.",
        city="San Francisco",
        hd_map=hd_map,
        agent_fn=agents_at,
        seed=404,
    )


SCENE_CACHE_ENV = "WAYFRAME_SCENE_CACHE"


def export_scenes(path: str | Path) -> None:
    """Write all scenes to a gzipped JSON file, for servers that should not run perception."""
    payload = [s.model_dump(mode="json") for s in generate_urban_scenes().values()]
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))


@lru_cache(maxsize=1)
def generate_urban_scenes() -> dict[str, DrivingScene]:
    """Return all 4 deterministic scenes, from the prebuilt file if WAYFRAME_SCENE_CACHE is set."""
    prebuilt = os.getenv(SCENE_CACHE_ENV)
    if prebuilt:
        with gzip.open(prebuilt, "rt", encoding="utf-8") as fh:
            loaded = [DrivingScene.model_validate(s) for s in json.load(fh)]
        return {s.scene_id: s for s in loaded}
    scenes = [
        _scene_sf_intersection(),
        _scene_highway_merge(),
        _scene_mission_crosswalk(),
        _scene_construction_zone(),
    ]
    return {s.scene_id: s for s in scenes}


def get_scene(scene_id: str) -> DrivingScene:
    scenes = generate_urban_scenes()
    if scene_id not in scenes:
        raise KeyError(f"Unknown scene_id '{scene_id}'. Available: {list(scenes.keys())}")
    return scenes[scene_id]


def scene_ground_truth(scene_id: str, t: float) -> list[OrientedBox3D]:
    """True agent boxes in world coordinates at time `t` (seconds) of a named scene."""
    get_scene(scene_id)
    if scene_id not in _SCENE_SCRIPTS:
        raise RuntimeError(f"Scene scripts are not loaded: unset {SCENE_CACHE_ENV} to evaluate")
    return _SCENE_SCRIPTS[scene_id](t)[1]


def collect_track_histories(
    scene: DrivingScene, frame_idx: int, n_hist: int = 10
) -> dict[str, list[OrientedBox3D]]:
    """Return each track's last `n_hist` boxes, all expressed in the ego frame of `frame_idx`.

    Tracked boxes are stored relative to the ego pose of their own frame. Without this shift, ego
    motion would look like agent motion.
    """
    ego = scene.frames[frame_idx].ego_pose
    histories: dict[str, list[OrientedBox3D]] = {}
    for past in scene.frames[max(0, frame_idx - n_hist + 1) : frame_idx + 1]:
        dx, dy = past.ego_pose.x - ego.x, past.ego_pose.y - ego.y
        for box in past.tracked_boxes:
            if box.track_id:
                histories.setdefault(box.track_id, []).append(
                    box.model_copy(update={"x": box.x + dx, "y": box.y + dy})
                )
    return histories


def list_scene_metadata() -> list[dict]:
    return [
        {
            "scene_id": s.scene_id,
            "name": s.name,
            "description": s.description,
            "city": s.city,
            "num_frames": len(s.frames),
            "dt_s": s.dt_s,
            "num_lanes": len(s.hd_map.lanes),
        }
        for s in generate_urban_scenes().values()
    ]
