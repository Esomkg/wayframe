"""VectorNet + Motion Transformer (MTR) 6-mode trajectory forecasting and ONNX runtime."""

from wayframe.forecasting.runtime import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_ONNX_PATH,
    ONNXMotionForecaster,
)

__all__ = [
    "DEFAULT_ARTIFACT_DIR",
    "DEFAULT_ONNX_PATH",
    "MotionTransformerMTR",
    "ONNXMotionForecaster",
    "export_onnx",
    "mtr_gmm_loss",
    "train_and_export",
]


def __getattr__(name: str):
    if name in {"MotionTransformerMTR", "mtr_gmm_loss"}:
        from wayframe.forecasting import model

        return getattr(model, name)
    if name in {"export_onnx", "train_and_export"}:
        from wayframe.forecasting import train

        return getattr(train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
