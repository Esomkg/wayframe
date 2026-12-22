"""Tests for M1: 3D LiDAR perception, BEV IoU/GIoU, AB3DMOT tracker, and driving scenes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wayframe.perception.lidar import (
    euclidean_cluster_3d,
    fit_oriented_box_3d,
    ransac_ground_segmentation,
    run_lidar_perception,
    voxel_downsample,
)
from wayframe.perception.scenes import generate_urban_scenes, get_scene, load_nuscenes_pcd_bin
from wayframe.perception.tracker import AB3DMOTTracker, bev_giou_oriented, bev_iou_oriented
from wayframe.schema import AgentClass, OrientedBox3D


def test_voxel_downsample_reduces_points() -> None:
    rng = np.random.default_rng(0)
    pts = rng.uniform(0.0, 1.0, size=(500, 4)).astype(np.float32)
    down = voxel_downsample(pts, voxel_size=0.25)
    assert 0 < len(down) < len(pts)
    assert down.shape[1] == 4


def test_ransac_ground_segmentation_separates_plane() -> None:
    rng = np.random.default_rng(1)
    ground = np.column_stack([rng.uniform(-20, 20, 400), rng.uniform(-20, 20, 400), rng.normal(0, 0.02, 400)])
    obj = np.column_stack([rng.uniform(4, 6, 60), rng.uniform(1, 2, 60), rng.uniform(0.5, 1.8, 60)])
    pts = np.vstack([ground, obj]).astype(np.float32)
    mask, normal, _ = ransac_ground_segmentation(pts, distance_thresh=0.15, seed=7)
    assert mask[:400].mean() > 0.95
    assert mask[400:].mean() < 0.05
    assert abs(normal[2]) > 0.95


def test_euclidean_cluster_and_obb_fit() -> None:
    rng = np.random.default_rng(2)
    c1 = np.column_stack([rng.uniform(8.0, 12.5, 40), rng.uniform(-1.0, 1.0, 40), rng.uniform(0.3, 1.8, 40)])
    c2 = np.column_stack([rng.uniform(-10.0, -9.4, 25), rng.uniform(3.0, 3.6, 25), rng.uniform(0.2, 1.9, 25)])
    clusters = euclidean_cluster_3d(np.vstack([c1, c2]).astype(np.float32), radius=1.0, min_points=6)
    assert len(clusters) == 2
    boxes = [b for cl in clusters if (b := fit_oriented_box_3d(cl)) is not None]
    classes = {b.agent_class for b in boxes}
    assert AgentClass.VEHICLE in classes
    assert AgentClass.PEDESTRIAN in classes


def test_bev_iou_and_giou_bounds() -> None:
    a = OrientedBox3D(x=0.0, y=0.0, z=0.8, length=4.5, width=2.0, height=1.5, yaw=0.0)
    b = OrientedBox3D(x=0.0, y=0.0, z=0.8, length=4.5, width=2.0, height=1.5, yaw=0.0)
    c = OrientedBox3D(x=15.0, y=0.0, z=0.8, length=4.5, width=2.0, height=1.5, yaw=0.3)
    assert abs(bev_iou_oriented(a, b) - 1.0) < 1e-6
    assert bev_iou_oriented(a, c) == 0.0
    assert -1.0 <= bev_giou_oriented(a, c) < 0.0


def test_ab3dmot_tracker_maintains_stable_id_and_velocity() -> None:
    tracker = AB3DMOTTracker(dt=0.1, min_hits=1)
    track_ids = []
    last_vx = 0.0
    for step in range(12):
        det = OrientedBox3D(
            x=5.0 + step * 1.0, y=0.0, z=0.8, length=4.5, width=1.9, height=1.5, yaw=0.0
        )
        tracks = tracker.step([det])
        assert len(tracks) == 1
        track_ids.append(tracks[0].track_id)
        last_vx = tracks[0].vx
    assert len(set(track_ids)) == 1
    assert 6.0 < last_vx < 13.0  # True vx = 10.0 m/s


def test_nuscenes_pcd_bin_loader(tmp_path: Path) -> None:
    sample = np.array([[1.0, 2.0, 0.5, 128.0, 3.0], [-4.0, 1.5, 1.2, 255.0, 7.0]], dtype=np.float32)
    pcd = tmp_path / "sweep.pcd.bin"
    sample.tofile(pcd)
    loaded = load_nuscenes_pcd_bin(pcd)
    assert loaded.shape == (2, 5)
    assert np.allclose(loaded[:, :3], sample[:, :3])
    assert 0.49 < loaded[0, 3] < 0.51


def test_urban_scenes_generation_and_perception() -> None:
    scenes = generate_urban_scenes()
    assert len(scenes) == 4
    sf = get_scene("sf-market-intersection")
    assert len(sf.frames) == 40
    assert len(sf.hd_map.lanes) >= 5
    f10 = sf.frames[10]
    assert len(f10.lidar_points) > 1000
    assert len(f10.detected_boxes) >= 3
    assert len(f10.tracked_boxes) >= 3
    boxes, mask = run_lidar_perception(np.array(f10.lidar_points, dtype=np.float32))
    assert mask.sum() > 200
    assert len(boxes) >= 3
