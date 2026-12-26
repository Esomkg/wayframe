"""Training, ONNX export, and PyTorch-vs-ONNX parity benchmark for MotionTransformerMTR."""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader, TensorDataset

from wayframe.forecasting.features import (
    HIST_DIM,
    MAP_DIM,
    N_NEIGHBORS,
    P_LANES,
    S_LANE_PTS,
    T_HIST,
)
from wayframe.forecasting.model import MotionTransformerMTR, mtr_gmm_loss
from wayframe.forecasting.procedural import build_training_dataset
from wayframe.forecasting.runtime import DEFAULT_ARTIFACT_DIR, DEFAULT_ONNX_PATH

DEFAULT_PT_PATH = DEFAULT_ARTIFACT_DIR / "mtr_forecaster.pt"
DEFAULT_REPORT_PATH = DEFAULT_ARTIFACT_DIR / "onnx_parity_report.json"


def export_onnx(
    model: MotionTransformerMTR,
    onnx_path: Path = DEFAULT_ONNX_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict:
    """Export MotionTransformerMTR to ONNX and verify numerical parity + CPU latency."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    dummy_hist = torch.randn(4, T_HIST, HIST_DIM, dtype=torch.float32)
    dummy_nb = torch.randn(4, N_NEIGHBORS, 6, dtype=torch.float32)
    dummy_map = torch.randn(4, P_LANES, S_LANE_PTS, MAP_DIM, dtype=torch.float32)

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
        "onnx_path": onnx_path.name,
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


def _loader(arrays: tuple[np.ndarray, ...], batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(*(torch.from_numpy(a) for a in arrays))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def _validate(model: MotionTransformerMTR, loader: DataLoader) -> dict[str, float]:
    """minADE@6 and most-likely-mode ADE on held-out random scenes."""
    model.eval()
    min_ade, top1_ade, n = 0.0, 0.0, 0
    for bh, bn, bm, bf in loader:
        logits, traj, _ = model(bh, bn, bm)
        ade = torch.linalg.norm(traj - bf[:, None], dim=-1).mean(dim=-1)
        min_ade += float(ade.min(dim=1).values.sum())
        top1_ade += float(ade[torch.arange(len(bh)), logits.argmax(dim=1)].sum())
        n += len(bh)
    model.train()
    return {"minADE_6": min_ade / n, "top1_ADE": top1_ade / n}


def train_and_export(
    epochs: int = 36,
    n_scenes: int = 2400,
    batch_size: int = 256,
    lr: float = 3e-3,
    onnx_path: Path = DEFAULT_ONNX_PATH,
    pt_path: Path = DEFAULT_PT_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    seed: int = 42,
) -> dict:
    """Train on random scenes, keep the best epoch on held-out random scenes, and export ONNX.

    The four named app scenes are not used for training or for picking the best epoch.
    """
    torch.manual_seed(seed)
    train_arrays = build_training_dataset(n_scenes, seed=seed * 1_000_000)
    val_arrays = build_training_dataset(max(8, min(160, n_scenes // 10)), seed=(seed + 1) * 1_000_000)
    train_loader = _loader(train_arrays, batch_size, shuffle=True)
    val_loader = _loader(val_arrays, 512, shuffle=False)

    model = MotionTransformerMTR(d_model=64, num_modes=6, future_steps=25, num_heads=4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score, best_state, best_val = math.inf, copy.deepcopy(model.state_dict()), {}
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for bh, bn, bm, bf in train_loader:
            opt.zero_grad()
            logits, traj, stds = model(bh, bn, bm)
            loss = mtr_gmm_loss(logits, traj, stds, bf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            epoch_loss += float(loss.item()) * len(bh)
        sched.step()
        val = _validate(model, val_loader)
        print(
            f"epoch {epoch + 1}/{epochs} loss={epoch_loss / len(train_arrays[0]):.4f} "
            f"val_minADE@6={val['minADE_6']:.3f} val_top1_ADE={val['top1_ADE']:.3f}",
            flush=True,
        )
        # The planner acts on the most likely modes, so score those as well as the best of six
        score = val["minADE_6"] + val["top1_ADE"]
        if score < best_score:
            best_score, best_state, best_val = score, copy.deepcopy(model.state_dict()), val

    model.load_state_dict(best_state)
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), pt_path)
    report = export_onnx(model, onnx_path=onnx_path, report_path=report_path)
    report["train_samples"] = len(train_arrays[0])
    report["val_minADE_6"] = round(best_val["minADE_6"], 4)
    report["val_top1_ADE"] = round(best_val["top1_ADE"], 4)
    report_path.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    summary = train_and_export()
    print(json.dumps(summary, indent=2))
