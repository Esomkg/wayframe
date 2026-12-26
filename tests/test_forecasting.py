"""Tests for M2: VectorNet/MTR 6-mode motion forecaster and ONNX parity."""

from __future__ import annotations

from pathlib import Path

import torch

from wayframe.forecasting.features import HIST_DIM, MAP_DIM
from wayframe.forecasting.model import MotionTransformerMTR, mtr_gmm_loss
from wayframe.forecasting.runtime import ONNXMotionForecaster
from wayframe.forecasting.train import DEFAULT_ONNX_PATH, export_onnx
from wayframe.perception.scenes import get_scene


def test_mtr_forward_shapes_and_loss() -> None:
    model = MotionTransformerMTR(d_model=32, num_modes=6, future_steps=25, num_heads=4)
    hist = torch.randn(3, 10, HIST_DIM)
    nb = torch.randn(3, 8, 6)
    mp = torch.randn(3, 8, 10, MAP_DIM)
    gt = torch.randn(3, 25, 2)

    logits, trajs, stds = model(hist, nb, mp)
    assert logits.shape == (3, 6)
    assert trajs.shape == (3, 6, 25, 2)
    assert stds.shape == (3, 6, 25, 2)
    assert (stds > 0).all()

    loss = mtr_gmm_loss(logits, trajs, stds, gt)
    assert torch.isfinite(loss)


def test_onnx_export_parity_and_size(tmp_path: Path) -> None:
    model = MotionTransformerMTR(d_model=64, num_modes=6, future_steps=25, num_heads=4)
    onnx_out = tmp_path / "mtr_test.onnx"
    report_out = tmp_path / "report.json"
    report = export_onnx(model, onnx_path=onnx_out, report_path=report_out)
    assert report["parity_passed"] is True
    assert report["model_size_mb"] < 10.0
    assert report["p95_latency_ms_batch4"] < 100.0


def test_onnx_runtime_scene_forecast() -> None:
    scene = get_scene("sf-market-intersection")
    forecaster = ONNXMotionForecaster(DEFAULT_ONNX_PATH)
    forecasts = forecaster.forecast_scene_frame(scene, frame_idx=12)
    assert len(forecasts) == len(scene.frames[12].tracked_boxes)
    for fc in forecasts:
        assert 1 <= len(fc.modes) <= 6
        prob_sum = sum(m.probability for m in fc.modes)
        assert abs(prob_sum - 1.0) < 0.02
        assert len(fc.modes[0].waypoints) == 25
