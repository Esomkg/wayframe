"""Production ONNX Runtime inference engine for 6-mode MTR motion forecasting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from wayframe.forecasting.features import decode_agent_forecast, extract_agent_features
from wayframe.schema import AgentForecast, DrivingScene, HDMap, OrientedBox3D

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"
DEFAULT_ONNX_PATH = DEFAULT_ARTIFACT_DIR / "mtr_forecaster.onnx"


class ONNXMotionForecaster:
    """Batched 6-mode trajectory forecaster backed by ONNX Runtime."""

    def __init__(self, onnx_path: str | Path = DEFAULT_ONNX_PATH) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            from wayframe.forecasting.train import train_and_export

            train_and_export(epochs=10, n_samples=1200, onnx_path=self.onnx_path)
        self.session = ort.InferenceSession(
            str(self.onnx_path), providers=["CPUExecutionProvider"]
        )

    def forecast_agents(
        self,
        agents: list[OrientedBox3D],
        histories: dict[str, list[OrientedBox3D]],
        hd_map: HDMap,
        ego_offset: tuple[float, float] = (0.0, 0.0),
    ) -> list[AgentForecast]:
        if not agents:
            return []

        hist_batch = []
        nb_batch = []
        map_batch = []
        for ag in agents:
            tid = ag.track_id or ""
            h, nb, mp = extract_agent_features(
                target=ag,
                history=histories.get(tid, [ag]),
                neighbors=agents,
                hd_map=hd_map,
                ego_offset=ego_offset,
            )
            hist_batch.append(h)
            nb_batch.append(nb)
            map_batch.append(mp)

        ort_inputs = {
            "agent_hist": np.stack(hist_batch, axis=0).astype(np.float32),
            "neighbors": np.stack(nb_batch, axis=0).astype(np.float32),
            "map_polylines": np.stack(map_batch, axis=0).astype(np.float32),
        }
        logits, trajs, stds = self.session.run(None, ort_inputs)

        return [
            decode_agent_forecast(agents[i], logits[i], trajs[i], stds[i])
            for i in range(len(agents))
        ]

    def forecast_scene_frame(
        self,
        scene: DrivingScene,
        frame_idx: int,
        extra_agents: list[OrientedBox3D] | None = None,
    ) -> list[AgentForecast]:
        """Collect 10-frame track histories up to frame_idx and forecast all tracked agents."""
        frame = scene.frames[frame_idx]
        start_idx = max(0, frame_idx - 9)
        histories: dict[str, list[OrientedBox3D]] = {}
        for f in range(start_idx, frame_idx + 1):
            for box in scene.frames[f].tracked_boxes:
                if box.track_id:
                    histories.setdefault(box.track_id, []).append(box)

        agents = list(frame.tracked_boxes)
        if extra_agents:
            for ex in extra_agents:
                agents.append(ex)
                if ex.track_id:
                    histories[ex.track_id] = [ex]

        return self.forecast_agents(
            agents=agents,
            histories=histories,
            hd_map=scene.hd_map,
            ego_offset=(frame.ego_pose.x, frame.ego_pose.y),
        )
