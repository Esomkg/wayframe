"""DynamoDB-backed telemetry & counterfactual replay store with zero-config local fallback."""

from __future__ import annotations

import logging
import os
import time
import uuid
from decimal import Decimal
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)
REPLAY_TTL_S = 30 * 24 * 3600


def _to_ddb(obj: Any) -> Any:
    if isinstance(obj, float):
        return Decimal(str(round(obj, 6)))
    if isinstance(obj, dict):
        return {k: _to_ddb(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_ddb(v) for v in obj]
    return obj


def _from_ddb(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _from_ddb(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_ddb(v) for v in obj]
    return obj


class TelemetryStore:
    """Stores counterfactual replay events in AWS DynamoDB or in-memory locally."""

    def __init__(self, table_name: str | None = None, region: str | None = None) -> None:
        self.table_name = table_name or os.getenv("WAYFRAME_DDB_TABLE")
        self.region = region or os.getenv("AWS_REGION", "eu-north-1")
        self._memory: list[dict[str, Any]] = []
        self._table = None
        if self.table_name:
            ddb = boto3.resource("dynamodb", region_name=self.region)
            self._table = ddb.Table(self.table_name)

    @property
    def backend(self) -> str:
        return f"dynamodb:{self.table_name}" if self._table is not None else "memory"

    def save_replay(self, record: dict[str, Any]) -> dict[str, Any]:
        item = {
            "pk": "REPLAY",
            "sk": f"{int(time.time() * 1000)}#{uuid.uuid4().hex[:8]}",
            "created_at": round(time.time(), 3),
            **record,
        }
        if self._table is not None:
            item["expires_at"] = int(time.time()) + REPLAY_TTL_S
            try:
                self._table.put_item(Item=_to_ddb(item))
            except (BotoCoreError, ClientError):
                # History is a nice-to-have: never fail a replan because it could not be saved
                logger.exception("Could not save replay")
        else:
            self._memory.insert(0, item)
            self._memory = self._memory[:50]
        return item

    def list_replays(self, limit: int = 20) -> list[dict[str, Any]]:
        if self._table is not None:
            resp = self._table.query(
                KeyConditionExpression="pk = :pk",
                ExpressionAttributeValues={":pk": "REPLAY"},
                ScanIndexForward=False,
                Limit=limit,
            )
            return [_from_ddb(it) for it in resp.get("Items", [])]
        return self._memory[:limit]
