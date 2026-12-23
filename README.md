# Wayframe

Waymo-style **3D Autonomous Perception, VectorNet/MTR Multi-Modal Motion Forecasting, Counterfactual Replanning, and 3D WebGL Telemetry Studio** built for a **$0/mo AWS Free-Tier + ONNX** stack.

## Architecture

```
3D LiDAR Sweeps (nuScenes .pcd.bin / Urban Scenes)
        │
        ▼
┌────────────────────────────────────────────────────────┐
│ 1. 3D Perception & Tracking (wayframe/perception/)     │
│  • Voxel Grid Downsampling + RANSAC Ground Plane       │
│  • cKDTree 3D Euclidean Clustering + PCA 3D OBB Fit    │
│  • AB3DMOT 9-state Kalman Filter + Hungarian GIoU MOT  │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ 2. VectorNet / MTR Forecaster (wayframe/forecasting/)  │
│  • Agent-centric Polyline Subgraph + Neighbor Encoder  │
│  • Agent-Map & Agent-Agent Multi-Head Cross-Attention  │
│  • 6-Mode GMM Trajectory Decoder (5.0s @ 5 Hz) + NMS   │
│  • Exported to ONNX (0.39 MB, 0.59 ms P50 CPU)         │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ 3. Counterfactual Planner & Eval Gate (planner/, evals)│
│  • Click-to-Drop Hazards (Jaywalker / Stalled / Cut-In)│
│  • 20-Candidate Frenet/MPC Lattice + Safety Critic     │
│  • CI Gate: minADE@6, minFDE@6, MR@2m, MOTA, Collisions│
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ 4. $0/mo AWS Serverless + 3D WebGL Studio (web/, infra)│
│  • FastAPI + Mangum AWS Lambda (ONNX Runtime)          │
│  • DynamoDB (Replays/Evals) + S3 + CloudFront OAC      │
│  • Next.js + React Three Fiber / Three.js 60 FPS UI    │
└────────────────────────────────────────────────────────┘
```

## Verified Benchmarks (`artifacts/eval_report.json` & `onnx_parity_report.json`)

| Metric | Value | CI Gate Threshold |
| --- | --- | --- |
| **minADE@6** (5.0s horizon) | **0.4918 m** | <= 1.25 m |
| **minFDE@6** (5.0s horizon) | **1.2478 m** | <= 2.60 m |
| **Miss Rate (MR@2m)** | **19.0%** | <= 35.0% |
| **Brier-minFDE** | **1.8366** | — |
| **3D Tracking MOTA** | **73.91%** (0 ID switches) | >= 70.0% |
| **Closed-Loop Collision Rate** | **0.0%** (5/5 safe plans) | == 0.0% |
| **ONNX Model Size** | **0.386 MB** | < 10.0 MB |
| **PyTorch vs ONNX Max Diff** | **3.8e-6** | < 1e-4 |
| **ONNX CPU Latency (batch=4)** | **0.594 ms P50** / 1.445 ms P95 | < 25 ms |

## Quickstart (Local)

```bash
# 1. Backend + ONNX Inference API (http://localhost:8000)
python3 -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  torch numpy scipy onnx onnxruntime fastapi uvicorn mangum pydantic boto3 pytest httpx ruff
pip install -e . --no-deps
uvicorn wayframe.api.app:app --reload --port 8000

# 2. 3D WebGL Telemetry Studio (http://localhost:3000)
cd web && npm install && npm run dev
```

## Training, Evaluation & Tests

```bash
# Retrain MotionTransformerMTR & export verified ONNX weights
python -m wayframe.forecasting.train

# Run Waymo-metric CI evaluation gate
python -m wayframe.evals.gate

# Run full pytest suite & linter
pytest
ruff check wayframe tests
```

## $0/mo AWS Serverless Deployment (`infra/terraform/` + `scripts/deploy_aws.sh`)

Builds `dist/wayframe-lambda.zip` (FastAPI + Mangum + ONNX Runtime), provisions S3 + CloudFront OAC, AWS Lambda + Function URL, and DynamoDB on-demand via Terraform, then builds and syncs the static 3D WebGL Studio to S3:

```bash
./scripts/deploy_aws.sh
```
