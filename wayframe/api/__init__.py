"""FastAPI + Mangum AWS Lambda inference and counterfactual replay API."""

from wayframe.api.app import app, handler

__all__ = ["app", "handler"]
