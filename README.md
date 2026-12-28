# Wayframe

Waymo-style **3D Autonomous Perception, VectorNet/MTR Multi-Modal Motion Forecasting, Counterfactual Replanning, and 3D WebGL Telemetry Studio** built for a **low-cost AWS serverless + ONNX** stack.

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
│  • Exported to ONNX (0.39 MB, 0.41 ms P50 CPU)         │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ 3. Counterfactual Planner & Eval Gate (planner/, evals)│
│  • Closed Loop: the car drives its own plan (5 Hz)     │
│  • Drop Hazards on the Road (Jaywalker/Stalled/Cut-In) │
│  • 108-Candidate Frenet/MPC Lattice + Safety Critic     │
│  • CI Gate: minADE@6, minFDE@6, MR@2m, MOTA, Collisions│
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ 4. AWS Serverless + 3D WebGL Studio (web/, infra)      │
│  • FastAPI + Mangum AWS Lambda (ONNX Runtime)          │
│  • DynamoDB (Replays/Evals) + S3 + CloudFront OAC      │
│  • Next.js + React Three Fiber / Three.js 60 FPS UI    │
└────────────────────────────────────────────────────────┘
```

## Benchmarks (`artifacts/eval_report.json` & `onnx_parity_report.json`)

Forecasts are scored on the four app scenes over 5 s, from real tracker output. The model never trains on these scenes. **All data is simulated**; no real-world driving data is used yet.

| Metric | Value | CI Gate Threshold |
| --- | --- | --- |
| **minADE@6** (5.0s horizon) | **0.48 m** | <= 1.25 m |
| **minFDE@6** (5.0s horizon) | **0.88 m** | <= 2.60 m |
| **Miss Rate (MR@2m)** | **9.8%** | <= 35.0% |
| **Most likely mode ADE** | **0.97 m** | < constant velocity (2.31 m), overall and in every scene |
| **3D Tracking MOTA** | **96.8%** (6 ID switches) | >= 70.0% |
| **Planner collisions, 5 fixed scenarios** | **0 of 5** | 0 |
| **Planner collisions, every scene frame** | **7 of 150** (6 unavoidable) | <= 10% |
| **Plans leaving the road, every scene frame** | **0 of 150** | 0 |
| **Plans going ahead of a pedestrian they could stop for** | **0 of 150** | 0 |
| **Mean progress** (share of holding current speed) | **61%** | >= 50% |
| **Planner stress test** (close jaywalker + turning car) | **collides** | reported only |
| **ONNX Model Size** | **0.387 MB** | < 10.0 MB |
| **PyTorch vs ONNX Max Diff** | **2.7e-5** | < 1e-4 |
| **ONNX CPU Latency (batch=4)** | **0.41 ms P50** / 0.47 ms P95 | < 25 ms |

**Known issues**

- In the gated jaywalker scenario the planner still goes ahead of him (`scenarios_failed_to_yield`: 1). The only contact-free moves it has there are to speed up slightly, because scripted cars and people do not react to a car that waits.
- The planner fails the reported stress test: a jaywalker 12 m ahead in the SF intersection while a car turns left across the ego lane and a pedestrian crosses.
- In the single-plan evaluation the planner is cautious in the roadworks scene and often waits behind the barrier. When driving (below) it goes around.
- Planner collisions are checked against the agents' true future positions. Each plan is followed for 5 s without replanning.

## Closed-Loop Driving

In the studio the car follows its own plan for 20 s and replans every 0.2 s. The scenes were scripted for 4 s, so these drives add road and later traffic; the benchmarks above still use the original 4 s. A dropped obstacle stays fixed to the road (a jaywalker walks across, a cut-in merges in front), and the car steers around it, slows, or stops. The studio says which, and how close it came.

- **It can still crash.** Something dropped about 12 m ahead at 50 km/h is too close to stop for, and is usually hit.
- **It can get boxed in.** After stopping it waits 2 s, then edges past, crossing the centre line if that is clear. It cannot reverse, so if it stops too close to something it stays there.
- **Nobody else reacts.** Other cars and people keep their scripted motion, whatever the car does.
- **LiDAR is not re-scanned after a drop.** Dropped obstacles have no LiDAR points, and the road is shown as scanned from the nearest place on the original drive. The planner is told exactly where the obstacle is.

`GET /api/scenes/{id}/playback` returns a whole drive. `POST /api/scenes/{id}/simulate` drives on from the moment obstacles are dropped.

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
# Retrain on random simulated scenes & export verified ONNX weights (about 35 min on 2 CPU cores)
python -m wayframe.forecasting.train

# Run Waymo-metric CI evaluation gate
python -m wayframe.evals.gate

# Run full pytest suite & linter
pytest
ruff check wayframe tests
```

## AWS Deployment

### From your browser (nothing to install)

Sign in to the AWS console, open CloudShell (the `>_` icon) and run:

```bash
rm -rf wayframe && git clone --depth 1 https://github.com/Esomkg/wayframe.git && ./wayframe/scripts/deploy_cloudshell.sh
```

It shows what it will create and waits for you to type `yes`, then prints the site's address. Run it again at any time to update the site. Add `plan` to see the changes without making them (it only creates the private bucket below), or `destroy` to remove the site.

- **Region:** `eu-north-1` (Stockholm). Accounts from AWS's newer project-based sign-up only allow the region picked at sign-up. To use another: `TF_VAR_aws_region=eu-west-2 ./wayframe/scripts/deploy_cloudshell.sh`, every time.
- **To be sure of paying nothing, use an AWS account on the Free plan.** On the Paid plan nothing can guarantee $0: light use should cost a few cents a month at most, but the API is public.
- **How it works:** GitHub builds the site after each change to `main` (the `deploy-bundle` release), so CloudShell only has to download it. Terraform's record is kept in a private `wayframe-tfstate-*` bucket, because CloudShell forgets files.

### From your own computer

You need an AWS account, plus `terraform`, the `aws` CLI (signed in), `npm`, `zip`, and the Python environment from the Quickstart.

```bash
./scripts/deploy_aws.sh
```

It builds the Lambda package, shows Terraform's plan and waits for you to type `yes`, then publishes the studio to S3 and CloudFront. To remove everything:

```bash
cd infra/terraform && terraform destroy
```

- **Cost:** meant to stay within AWS's always-free Lambda, DynamoDB and CloudFront allowances for light use. S3 storage is only free through new-account credits, and costs cents a month otherwise. Set a billing alert: the API is public, so heavy traffic would cost money.
- **State:** Terraform records what it created in `infra/terraform/terraform.tfstate`, which git ignores. Keep that file, or `terraform destroy` will not know what to remove.
- **Check the package without AWS:** `./scripts/build_lambda.sh`, then `python3.12 -I scripts/check_lambda.py dist/lambda_pkg` with `boto3` installed. CI runs this on every pull request.
