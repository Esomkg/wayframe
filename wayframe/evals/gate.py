"""CI Evaluation Gate enforcing Waymo-grade forecasting, tracking, and safety thresholds."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from wayframe.evals.metrics import run_full_evaluation
from wayframe.forecasting.runtime import DEFAULT_ARTIFACT_DIR, DEFAULT_ONNX_PATH

THRESHOLDS = {
    "minADE_6_max": 1.25,
    "minFDE_6_max": 2.60,
    "miss_rate_2m_max": 0.35,
    "mota_min": 0.70,
    "collision_rate_max": 0.0,
    # Five fixed cases can pass by luck, so also cap collisions across every scene frame. This is
    # a ceiling to stop regressions, not a safe level: lower it as the planner improves.
    "all_frames_collision_rate_max": 0.10,
    "all_frames_off_road_max": 0,
    "all_frames_failed_to_yield_max": 0,
    "mean_progress_min": 0.5,
}


def check_gate(report: dict) -> tuple[bool, list[str]]:
    failures: list[str] = []
    fc = report["forecasting"]
    tr = report["tracking"]
    sf = report["safety"]

    if fc["minADE_6"] > THRESHOLDS["minADE_6_max"]:
        failures.append(f"minADE@6 {fc['minADE_6']} > {THRESHOLDS['minADE_6_max']}")
    if fc["minFDE_6"] > THRESHOLDS["minFDE_6_max"]:
        failures.append(f"minFDE@6 {fc['minFDE_6']} > {THRESHOLDS['minFDE_6_max']}")
    if fc["miss_rate_2m"] > THRESHOLDS["miss_rate_2m_max"]:
        failures.append(f"MR@2m {fc['miss_rate_2m']} > {THRESHOLDS['miss_rate_2m_max']}")
    # Absolute limits can hide a useless model, so it must also beat assuming constant velocity
    for name, m in [("all scenes", fc), *fc["per_scene"].items()]:
        if m["top1_ADE"] >= m["const_velocity_ADE"]:
            failures.append(
                f"top-1 ADE {m['top1_ADE']} does not beat constant velocity "
                f"{m['const_velocity_ADE']} ({name})"
            )
    if tr["mota"] < THRESHOLDS["mota_min"]:
        failures.append(f"MOTA {tr['mota']} < {THRESHOLDS['mota_min']}")
    if sf["collision_rate"] > THRESHOLDS["collision_rate_max"]:
        failures.append(f"collision_rate {sf['collision_rate']} > {THRESHOLDS['collision_rate_max']}")
    if sf["all_frames_collision_rate"] > THRESHOLDS["all_frames_collision_rate_max"]:
        failures.append(
            f"all_frames_collision_rate {sf['all_frames_collision_rate']} > "
            f"{THRESHOLDS['all_frames_collision_rate_max']}"
        )
    for key in ("all_frames_off_road", "all_frames_failed_to_yield"):
        if sf[key] > THRESHOLDS[f"{key}_max"]:
            failures.append(f"{key} {sf[key]} > {THRESHOLDS[f'{key}_max']}")
    if sf["mean_progress"] < THRESHOLDS["mean_progress_min"]:
        failures.append(f"mean_progress {sf['mean_progress']} < {THRESHOLDS['mean_progress_min']}")
    return len(failures) == 0, failures


def main() -> int:
    report = run_full_evaluation(onnx_path=DEFAULT_ONNX_PATH)
    passed, failures = check_gate(report)
    payload = {"passed": passed, "failures": failures, "thresholds": THRESHOLDS, "metrics": report}

    out_path = Path(DEFAULT_ARTIFACT_DIR) / "eval_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
