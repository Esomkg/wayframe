"""Training, ONNX export, and PyTorch-vs-ONNX parity benchmark for MotionTransformerMTR."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader, TensorDataset

from wayframe.forecasting.features import N_NEIGHBORS, P_LANES, S_LANE_PTS, T_HIST
from wayframe.forecasting.model import MotionTransformerMTR, mtr_gmm_loss

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"
DEFAULT_ONNX_PATH = DEFAULT_ARTIFACT_DIR / "mtr_forecaster.onnx"
DEFAULT_PT_PATH = DEFAULT_ARTIFACT_DIR / "mtr_forecaster.pt"
DEFAULT_REPORT_PATH = DEFAULT_ARTIFACT_DIR / "onnx_parity_report.json"


def build_training_dataset(
    n_samples: int = 2400, future_steps: int = 25, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize diverse multi-modal driving rollouts in canonical agent-centric coordinates.

    Covers 5 realistic maneuvers: straight cruise, acceleration/braking, lane-change left/right,
    unprotected left/right intersection turns, and pedestrian crosswalk motion.
    """
    rng = np.random.default_rng(seed)
    hists = np.zeros((n_samples, T_HIST, 6), dtype=np.float32)
    nbs = np.zeros((n_samples, N_NEIGHBORS, 6), dtype=np.float32)
    maps = np.zeros((n_samples, P_LANES, S_LANE_PTS, 4), dtype=np.float32)
    futures = np.zeros((n_samples, future_steps, 2), dtype=np.float32)

    t_hist = np.arange(-(T_HIST - 1), 1, dtype=np.float32) * 0.1
    t_fut = np.arange(1, future_steps + 1, dtype=np.float32) * 0.2

    for i in range(n_samples):
        maneuver = i % 5
        if maneuver == 0:  # Straight cruise
            v0 = float(rng.uniform(4.0, 18.0))
            acc = float(rng.uniform(-0.8, 0.8))
            lat_v = 0.0
            yaw_rate = 0.0
        elif maneuver == 1:  # Braking / yielding for lead vehicle
            v0 = float(rng.uniform(5.0, 15.0))
            acc = float(rng.uniform(-3.2, -1.0))
            lat_v = 0.0
            yaw_rate = 0.0
            # Place a slower lead neighbor directly ahead
            nbs[i, 0] = [float(rng.uniform(6.0, 16.0)), 0.0, max(0.0, v0 - 5.0), 0.0, 0.25, 1.0]
        elif maneuver == 2:  # Lane change left or right
            v0 = float(rng.uniform(7.0, 16.0))
            acc = float(rng.uniform(-0.5, 0.6))
            sign = 1.0 if rng.random() > 0.5 else -1.0
            lat_v = sign * float(rng.uniform(0.6, 1.3))
            yaw_rate = 0.0
        elif maneuver == 3:  # Intersection turn
            v0 = float(rng.uniform(4.0, 9.0))
            acc = float(rng.uniform(-0.6, 0.4))
            sign = 1.0 if rng.random() > 0.5 else -1.0
            lat_v = 0.0
            yaw_rate = sign * float(rng.uniform(0.14, 0.28))
        else:  # Pedestrian / cyclist
            v0 = float(rng.uniform(1.0, 5.0))
            acc = float(rng.uniform(-0.2, 0.2))
            lat_v = float(rng.uniform(-0.2, 0.2))
            yaw_rate = float(rng.uniform(-0.04, 0.04))

        # Populate history in agent-centric frame
        for k, th in enumerate(t_hist):
            vx_k = max(0.0, v0 + acc * th)
            vy_k = lat_v
            xh = v0 * th + 0.5 * acc * th * th
            yh = lat_v * th + 0.5 * v0 * yaw_rate * th * th
            psi = yaw_rate * th
            hists[i, k] = [xh, yh, vx_k, vy_k, math.cos(psi), math.sin(psi)]

        # Populate HD map lane polylines aligned with intended corridor
        for p in range(3):
            lane_y = (p - 1) * 3.6
            xs = np.linspace(-5.0, 45.0, S_LANE_PTS + 1)
            ys = lane_y + 0.5 * yaw_rate * np.maximum(xs, 0.0) ** 2 / max(v0, 2.0)
            for s in range(S_LANE_PTS):
                maps[i, p, s] = [xs[s], ys[s], xs[s + 1] - xs[s], ys[s + 1] - ys[s]]

        # Populate ground-truth future trajectory
        x_cur, y_cur, psi_cur, v_cur = 0.0, 0.0, 0.0, v0
        for k in range(future_steps):
            dt = 0.2
            v_cur = max(0.0, v_cur + acc * dt)
            psi_cur += yaw_rate * dt
            # Smooth lateral displacement capped at one lane width (~3.6m)
            vy_step = lat_v * math.exp(-0.25 * t_fut[k])
            x_cur += (v_cur * math.cos(psi_cur) - vy_step * math.sin(psi_cur)) * dt
            y_cur += (v_cur * math.sin(psi_cur) + vy_step * math.cos(psi_cur)) * dt
            futures[i, k] = [x_cur, y_cur]

    return hists, nbs, maps, futures


def export_onnx(
    model: MotionTransformerMTR,
    onnx_path: Path = DEFAULT_ONNX_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict:
    """Export MotionTransformerMTR to ONNX and verify numerical parity + CPU latency."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    dummy_hist = torch.randn(4, T_HIST, 6, dtype=torch.float32)
    dummy_nb = torch.randn(4, N_NEIGHBORS, 6, dtype=torch.float32)
    dummy_map = torch.randn(4, P_LANES, S_LANE_PTS, 4, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_hist, dummy_nb, dummy_map),
        str(onnx_path),
        input_names=["agent_hist", "neighbors", "map_polylines"],
        output_names=["mode_logits", "trajectories", "stds"],
        dynamic_axes={
            "agent_hist": {0: "batch"},
            "neighbors": {0: "batch"},
            "map_polylines": {0: "batch"},
            "mode_logits": {0: "batch"},
            "trajectories": {0: "batch"},
            "stds": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    with torch.no_grad():
        pt_logits, pt_traj, pt_stds = model(dummy_hist, dummy_nb, dummy_map)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_inputs = {
        "agent_hist": dummy_hist.numpy(),
        "neighbors": dummy_nb.numpy(),
        "map_polylines": dummy_map.numpy(),
    }
    ort_logits, ort_traj, ort_stds = sess.run(None, ort_inputs)

    max_diff_logits = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
    max_diff_traj = float(np.max(np.abs(pt_traj.numpy() - ort_traj)))
    max_diff_stds = float(np.max(np.abs(pt_stds.numpy() - ort_stds)))

    # Latency benchmark (50 iterations, batch=4 agents)
    latencies_ms = []
    for _ in range(50):
        t0 = time.perf_counter()
        sess.run(None, ort_inputs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    report = {
        "onnx_path": str(onnx_path),
        "model_size_mb": round(size_mb, 3),
        "max_abs_diff_logits": max_diff_logits,
        "max_abs_diff_trajectories": max_diff_traj,
        "max_abs_diff_stds": max_diff_stds,
        "parity_passed": max(max_diff_logits, max_diff_traj, max_diff_stds) < 1e-4,
        "p50_latency_ms_batch4": round(float(np.percentile(latencies_ms, 50)), 3),
        "p95_latency_ms_batch4": round(float(np.percentile(latencies_ms, 95)), 3),
    }
    report_path.write_text(json.dumps(report, indent=2))
    return report


def train_and_export(
    epochs: int = 18,
    n_samples: int = 2400,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    onnx_path: Path = DEFAULT_ONNX_PATH,
    pt_path: Path = DEFAULT_PT_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    seed: int = 42,
) -> dict:
    """Train MotionTransformerMTR on CPU and export verified ONNX weights."""
    torch.manual_seed(seed)
    hists, nbs, maps, futures = build_training_dataset(n_samples=n_samples, seed=seed)
    ds = TensorDataset(
        torch.from_numpy(hists),
        torch.from_numpy(nbs),
        torch.from_numpy(maps),
        torch.from_numpy(futures),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = MotionTransformerMTR(d_model=64, num_modes=6, future_steps=25, num_heads=4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    final_loss = 0.0
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        for bh, bn, bm, bf in loader:
            opt.zero_grad()
            logits, traj, stds = model(bh, bn, bm)
            loss = mtr_gmm_loss(logits, traj, stds, bf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            epoch_loss += float(loss.item()) * len(bh)
        sched.step()
        final_loss = epoch_loss / len(ds)

    pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), pt_path)
    report = export_onnx(model, onnx_path=onnx_path, report_path=report_path)
    report["final_train_loss"] = round(final_loss, 4)
    report_path.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    summary = train_and_export()
    print(json.dumps(summary, indent=2))
