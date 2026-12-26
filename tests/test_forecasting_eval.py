"""Tests for training data realism, ego-motion handling, and scoring on the app's own scenes."""

from __future__ import annotations

import copy
import math

import numpy as np

from wayframe.evals.gate import check_gate
from wayframe.evals.metrics import evaluate_forecasting_metrics
from wayframe.forecasting.procedural import build_training_dataset
from wayframe.perception.scenes import (
    collect_track_histories,
    generate_urban_scenes,
    scene_ground_truth,
)


def test_history_is_in_current_ego_frame() -> None:
    """A parked van must look stationary in its history even though the ego is moving."""
    scene = generate_urban_scenes()["mission-crosswalk"]
    frame = scene.frames[15]
    van = next(b for b in frame.gt_boxes if b.track_id == "gt-parked-van")
    track = min(frame.tracked_boxes, key=lambda b: math.hypot(b.x - van.x, b.y - van.y))
    xs = [b.x for b in collect_track_histories(scene, 15)[track.track_id]]
    ego_travel = frame.ego_pose.x - scene.frames[6].ego_pose.x
    assert len(xs) >= 5
    assert ego_travel > 5.0
    assert max(xs) - min(xs) < 1.5


def test_scene_ground_truth_matches_frames() -> None:
    for scene in generate_urban_scenes().values():
        frame = scene.frames[30]
        for truth, box in zip(scene_ground_truth(scene.scene_id, 3.0), frame.gt_boxes):
            assert math.isclose(truth.x - frame.ego_pose.x, box.x, abs_tol=0.01)
            assert math.isclose(truth.y - frame.ego_pose.y, box.y, abs_tol=0.01)


def test_training_data_is_deterministic_and_finite() -> None:
    first = build_training_dataset(2, seed=5, workers=1)
    second = build_training_dataset(2, seed=5, workers=1)
    assert len(first[0]) > 20
    for a, b in zip(first, second):
        assert np.isfinite(a).all()
        assert np.array_equal(a, b)


def test_forecaster_beats_constant_velocity_in_every_scene() -> None:
    fc = evaluate_forecasting_metrics()
    assert fc["forecasts_scored"] > 500
    assert set(fc["per_scene"]) == set(generate_urban_scenes())
    for scores in fc["per_scene"].values():
        assert scores["top1_ADE"] < scores["const_velocity_ADE"]

    report = {
        "forecasting": fc,
        "tracking": {"mota": 1.0},
        "safety": {
            "collision_rate": 0.0,
            "all_frames_collision_rate": 0.0,
            "all_frames_off_road": 0,
            "all_frames_failed_to_yield": 0,
            "mean_progress": 1.0,
        },
    }
    assert check_gate(report) == (True, [])
    worse = copy.deepcopy(report)
    worse["forecasting"]["per_scene"]["bay-bridge-merge"]["top1_ADE"] = 99.0
    passed, failures = check_gate(worse)
    assert not passed
    assert "bay-bridge-merge" in failures[0]
