"""LiDAR 3D perception pipeline: voxel downsampling, RANSAC ground removal, 3D clustering, and OBB fitting."""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from wayframe.schema import AgentClass, OrientedBox3D


def voxel_downsample(points: np.ndarray, voxel_size: float = 0.2) -> np.ndarray:
    """Vectorized voxel-grid centroid downsampling for NxD point clouds (first 3 cols = xyz)."""
    if points.size == 0 or voxel_size <= 0:
        return points.copy()
    coords = np.floor(points[:, :3] / voxel_size).astype(np.int64)
    _, inv, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    out = np.zeros((len(counts), points.shape[1]), dtype=np.float32)
    np.add.at(out, inv, points)
    out /= counts[:, None]
    return out


def ransac_ground_segmentation(
    points: np.ndarray,
    distance_thresh: float = 0.22,
    n_iters: int = 80,
    min_normal_z: float = 0.85,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a near-horizontal ground plane with RANSAC and return (ground_mask, normal, d)."""
    n_pts = len(points)
    if n_pts < 3:
        return np.zeros(n_pts, dtype=bool), np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0

    xyz = points[:, :3].astype(np.float64)
    # Candidate seed points biased toward lower z values (road surface)
    z_cutoff = np.percentile(xyz[:, 2], 45)
    low_indices = np.flatnonzero(xyz[:, 2] <= z_cutoff + 0.35)
    if len(low_indices) < 3:
        low_indices = np.arange(n_pts)

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(n_pts, dtype=bool)
    best_count = -1
    best_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    best_d = 0.0

    for _ in range(n_iters):
        sample = rng.choice(low_indices, size=3, replace=False)
        p0, p1, p2 = xyz[sample[0]], xyz[sample[1]], xyz[sample[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            continue
        normal /= norm
        if normal[2] < 0:
            normal = -normal
        if normal[2] < min_normal_z:
            continue
        d = -float(np.dot(normal, p0))
        dists = np.abs(xyz @ normal + d)
        inliers = dists <= distance_thresh
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_inliers = inliers
            best_normal = normal
            best_d = d

    # Refine plane via SVD on all inliers
    if best_count >= 3:
        inlier_pts = xyz[best_inliers]
        centroid = inlier_pts.mean(axis=0)
        _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
        refined_normal = vt[-1]
        if refined_normal[2] < 0:
            refined_normal = -refined_normal
        if refined_normal[2] >= min_normal_z:
            best_normal = refined_normal
            best_d = -float(np.dot(best_normal, centroid))
            best_inliers = np.abs(xyz @ best_normal + best_d) <= distance_thresh

    return best_inliers, best_normal.astype(np.float32), float(best_d)


def euclidean_cluster_3d(
    points_xyz: np.ndarray,
    radius: float = 0.9,
    min_points: int = 6,
    max_points: int = 2500,
) -> list[np.ndarray]:
    """3D Euclidean connected-components clustering using cKDTree."""
    n_pts = len(points_xyz)
    if n_pts < min_points:
        return []

    tree = cKDTree(points_xyz[:, :3])
    neighbors_list = tree.query_ball_point(points_xyz[:, :3], r=radius)
    visited = np.zeros(n_pts, dtype=bool)
    clusters: list[np.ndarray] = []

    for i in range(n_pts):
        if visited[i]:
            continue
        visited[i] = True
        queue: deque[int] = deque([i])
        comp: list[int] = []
        while queue:
            curr = queue.popleft()
            comp.append(curr)
            for nb in neighbors_list[curr]:
                if not visited[nb]:
                    visited[nb] = True
                    queue.append(nb)
        if min_points <= len(comp) <= max_points:
            clusters.append(points_xyz[comp])

    return clusters


def _classify_cluster(length: float, width: float, height: float) -> AgentClass | None:
    """Classify a 3D cluster by physical bounding-box dimensions."""
    if height < 0.45 or height > 4.2 or length > 14.0 or width > 4.2:
        return None
    if length <= 1.2 and width <= 1.2 and 1.1 <= height <= 2.2:
        return AgentClass.PEDESTRIAN
    if 1.1 < length <= 2.3 and width <= 1.15 and 0.9 <= height <= 2.0:
        return AgentClass.CYCLIST
    if length <= 2.4 and height <= 1.15:
        return AgentClass.BARRIER
    if 2.2 <= length <= 13.0 and 1.1 <= width <= 3.5 and 0.9 <= height <= 3.8:
        return AgentClass.VEHICLE
    return None


def fit_oriented_box_3d(cluster_xyz: np.ndarray) -> OrientedBox3D | None:
    """Fit a minimum-area BEV PCA-oriented 3D bounding box to a cluster."""
    if len(cluster_xyz) < 4:
        return None

    xy = cluster_xyz[:, :2].astype(np.float64)
    z = cluster_xyz[:, 2].astype(np.float64)
    mean_xy = xy.mean(axis=0)
    centered = xy - mean_xy

    cov = np.cov(centered.T) if len(xy) > 2 else np.eye(2)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]
    yaw = float(np.arctan2(principal[1], principal[0]))

    cos_y, sin_y = np.cos(-yaw), np.sin(-yaw)
    rot = np.array([[cos_y, -sin_y], [sin_y, cos_y]])
    local_xy = centered @ rot.T

    min_xy = local_xy.min(axis=0)
    max_xy = local_xy.max(axis=0)
    length = float(max(max_xy[0] - min_xy[0], 0.5))
    width = float(max(max_xy[1] - min_xy[1], 0.5))
    if width > length:
        length, width = width, length
        yaw = float(((yaw + np.pi / 2 + np.pi) % (2 * np.pi)) - np.pi)

    z_min, z_max = float(z.min()), float(z.max())
    height = float(max(z_max - z_min, 0.5))

    agent_class = _classify_cluster(length, width, height)
    if agent_class is None:
        return None

    local_center = 0.5 * (min_xy + max_xy)
    inv_rot = rot.T
    world_xy = mean_xy + local_center @ inv_rot.T
    world_z = 0.5 * (z_min + z_max)

    # Confidence increases with point density
    conf = float(min(0.99, 0.55 + 0.45 * (1.0 - np.exp(-len(cluster_xyz) / 25.0))))
    return OrientedBox3D(
        x=round(float(world_xy[0]), 3),
        y=round(float(world_xy[1]), 3),
        z=round(world_z, 3),
        length=round(length, 3),
        width=round(width, 3),
        height=round(height, 3),
        yaw=round(yaw, 4),
        agent_class=agent_class,
        confidence=round(conf, 3),
    )


def run_lidar_perception(
    points: np.ndarray,
    voxel_size: float = 0.2,
    cluster_radius: float = 1.05,
    min_cluster_points: int = 6,
    seed: int = 42,
) -> tuple[list[OrientedBox3D], np.ndarray]:
    """Full 3D LiDAR perception pipeline: downsample -> RANSAC ground -> cluster -> OBBs."""
    if len(points) == 0:
        return [], np.zeros(0, dtype=bool)

    down = voxel_downsample(points, voxel_size=voxel_size)
    ground_mask, _, _ = ransac_ground_segmentation(down, seed=seed)
    non_ground = down[~ground_mask]

    # Filter out ego roof/hood points and far-field environment clutter (> 65m or > 3.6m high)
    dist_xy = np.hypot(non_ground[:, 0], non_ground[:, 1])
    keep = (dist_xy > 2.2) & (dist_xy < 65.0) & (non_ground[:, 2] < 3.6) & (non_ground[:, 2] > -0.3)
    # Exclude static building facades if semantic label col (col 4) indicates environment=4
    if non_ground.shape[1] >= 5:
        keep &= np.round(non_ground[:, 4]) != 4
    fg_pts = non_ground[keep]

    clusters = euclidean_cluster_3d(
        fg_pts[:, :3], radius=cluster_radius, min_points=min_cluster_points
    )
    boxes: list[OrientedBox3D] = []
    for cl in clusters:
        box = fit_oriented_box_3d(cl)
        if box is not None:
            boxes.append(box)
    return boxes, ground_mask
