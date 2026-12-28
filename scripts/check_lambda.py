"""Run the built Lambda package the way AWS does, without AWS.

Usage: python3.12 -I scripts/check_lambda.py dist/lambda_pkg
Needs Python 3.12 with boto3 installed, as in the Lambda runtime.
"""

import base64
import gzip
import json
import os
import sys
import time
from pathlib import Path

pkg = Path(sys.argv[1]).resolve()
os.environ["WAYFRAME_SCENE_CACHE"] = str(pkg / "artifacts" / "scenes.json.gz")
os.environ.pop("WAYFRAME_DDB_TABLE", None)
sys.path.insert(0, str(pkg))

start = time.perf_counter()
from wayframe.api.app import handler  # noqa: E402

assert Path(sys.modules["wayframe"].__file__).is_relative_to(pkg), "imported wayframe from elsewhere"
print(f"import: {time.perf_counter() - start:.2f} s")


def call(method: str, path: str, body: dict | None = None) -> dict:
    """Send a Lambda function URL event and return the JSON reply."""
    event = {
        "version": "2.0", "routeKey": "$default", "rawPath": path, "rawQueryString": "",
        "headers": {"content-type": "application/json", "accept-encoding": "gzip", "host": "x.lambda-url.eu-north-1.on.aws"},
        "requestContext": {
            "http": {"method": method, "path": path, "protocol": "HTTP/1.1", "sourceIp": "127.0.0.1"},
            "stage": "$default", "domainName": "x.lambda-url.eu-north-1.on.aws",
        },
        "body": json.dumps(body) if body else None, "isBase64Encoded": False,
    }
    t0 = time.perf_counter()
    reply = handler(event, None)
    text = sent = reply["body"]
    if reply.get("isBase64Encoded"):
        raw = base64.b64decode(sent)
        text = (gzip.decompress(raw) if reply["headers"].get("content-encoding") == "gzip" else raw).decode()
    assert reply["statusCode"] == 200, (path, reply["statusCode"], text[:300])
    assert len(sent) < 6_000_000, "over Lambda's 6 MB reply limit"
    print(f"{method} {path}: 200, {len(sent) // 1024} KB sent, {time.perf_counter() - t0:.2f} s")
    return json.loads(text)


assert call("GET", "/api/health")["onnx_model_exists"]
scenes = call("GET", "/api/scenes")["scenes"]
assert len(scenes) == 4
for scene in scenes:
    path = f"/api/scenes/{scene['scene_id']}"
    assert call("GET", path)["hd_map"]["lanes"]
    frames = call("GET", f"{path}/playback")["frames"]
    assert len(frames) == scene["num_frames"]
    ego = frames[0]["ego_pose"]
    hazard = {"obstacle_id": "t", "kind": "stalled_vehicle", "x": ego["x"] + 35, "y": ego["y"], "from_frame": 0}
    assert call("POST", f"{path}/simulate", {"obstacles": [hazard]})["outcome"] != "hit"
assert call("GET", "/api/evals")["eval_gate"]["passed"]
for heavy in ("scipy", "torch"):
    assert heavy not in sys.modules, f"{heavy} should not be needed at runtime"
print("Lambda package OK")
