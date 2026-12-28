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
│  • Click-to-Drop Hazards (Jaywalker / Stalled / Cut-In)│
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
- The planner is cautious in the roadworks scene. It often waits behind the barrier rather than merging around it.
- Planner collisions are checked against the agents' true future positions. Each plan is followed for 5 s without replanning.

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

### From GitHub (nothing to install)

GitHub's machines do the work, and no AWS keys are stored.

**To be sure of paying nothing, use an AWS account on the Free plan.** On the Paid plan nothing can guarantee $0: light use should cost a few cents a month at most, but the API is public and billing alerts do not stop spending.

1. **Once:** sign in to the AWS console, open CloudShell (the `>_` icon), and run this with your own email for billing alerts:

   ```bash
   curl -fsSLO https://raw.githubusercontent.com/Esomkg/wayframe/main/infra/bootstrap/github-deploy.yaml && aws cloudformation deploy --region eu-north-1 --stack-name wayframe-deployer --template-file github-deploy.yaml --capabilities CAPABILITY_NAMED_IAM --parameter-overrides AlertEmail=you@example.com && aws sts get-caller-identity --query Account --output text
   ```

   It prints your 12-digit AWS account ID.
2. On GitHub, open **Actions > Deploy > Run workflow**, enter the account ID and choose `plan` to see what would be created.
3. Run it again with `deploy`. The run's summary page shows the live address. Choose `destroy` to remove the site.

This repository is public, so its workflow logs are too. The account ID is masked in them.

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
