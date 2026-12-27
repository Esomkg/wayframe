"""3D LiDAR perception, multi-object tracking, and driving scene generation.

Names load on first use. The deployed API only reads prebuilt scenes, so it must be able to import
this package without the LiDAR and tracking code, which needs SciPy.
"""

from importlib import import_module

_MODULE_BY_NAME = {
    "AB3DMOTTracker": "tracker",
    "bev_giou_oriented": "tracker",
    "bev_iou_oriented": "tracker",
    "euclidean_cluster_3d": "lidar",
    "fit_oriented_box_3d": "lidar",
    "ransac_ground_segmentation": "lidar",
    "run_lidar_perception": "lidar",
    "voxel_downsample": "lidar",
    "generate_urban_scenes": "scenes",
    "get_scene": "scenes",
    "list_scene_metadata": "scenes",
    "load_nuscenes_pcd_bin": "scenes",
}

__all__ = sorted(_MODULE_BY_NAME)


def __getattr__(name: str):
    if name in _MODULE_BY_NAME:
        return getattr(import_module(f"wayframe.perception.{_MODULE_BY_NAME[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
