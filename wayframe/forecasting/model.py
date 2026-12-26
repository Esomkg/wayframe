"""PyTorch VectorNet polyline encoder + Waymo Motion Transformer (MTR) 6-mode GMM decoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from wayframe.forecasting.features import HIST_DIM, MAP_DIM


class PolylineSubgraph(nn.Module):
    """VectorNet-style polyline subgraph encoder with residual max-pool aggregation."""

    def __init__(self, in_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, P, S, F)
        h = self.fc1(x)
        pooled = h.max(dim=2, keepdim=True).values.expand_as(h)
        h2 = self.fc2(torch.cat([h, pooled], dim=-1))
        return h2.max(dim=2).values  # (B, P, D)


class MotionTransformerMTR(nn.Module):
    """Compact Waymo MTR-inspired multi-modal motion forecaster (ONNX-exportable).

    Inputs (agent-centric canonical frame):
      - agent_hist:    (B, T_hist=10, 7)  [x, y, vx, vy, cos_yaw, sin_yaw, class_norm]
      - neighbors:     (B, N_nb=8, 6)     [dx, dy, dvx, dvy, class_norm, valid]
      - map_polylines: (B, P_lanes=8, S=10, 6) [x0, y0, dx, dy, is_turn, is_side]

    Outputs:
      - mode_logits:   (B, K=6)
      - trajectories:  (B, K=6, T_fut=25, 2)  (5.0s horizon at 5 Hz)
      - stds:          (B, K=6, T_fut=25, 2)  (positive Gaussian stddevs in meters)
    """

    def __init__(
        self,
        d_model: int = 64,
        num_modes: int = 6,
        future_steps: int = 25,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_modes = num_modes
        self.future_steps = future_steps

        self.hist_enc = nn.Sequential(
            nn.Linear(HIST_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.hist_temporal = nn.GRU(d_model, d_model, batch_first=True)
        self.neighbor_enc = nn.Sequential(
            nn.Linear(6, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.map_enc = PolylineSubgraph(in_dim=MAP_DIM, hidden_dim=d_model)

        # Agent-to-Scene (map + neighbors) cross-attention
        self.scene_attn = nn.MultiheadAttention(d_model, num_heads=num_heads, batch_first=True)
        self.scene_norm = nn.LayerNorm(d_model)

        # Learned intention query embeddings (MTR)
        self.mode_queries = nn.Parameter(torch.randn(1, num_modes, d_model) * 0.08)
        self.mode_attn = nn.MultiheadAttention(d_model, num_heads=num_heads, batch_first=True)
        self.mode_norm = nn.LayerNorm(d_model)

        self.mode_score_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.traj_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, future_steps * 4),  # dx, dy, log_sx, log_sy
        )

    def forward(
        self,
        agent_hist: torch.Tensor,
        neighbors: torch.Tensor,
        map_polylines: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = agent_hist.shape[0]
        h_seq = self.hist_enc(agent_hist)
        _, h_last = self.hist_temporal(h_seq)
        ego_tok = h_last.transpose(0, 1)  # (B, 1, D)

        nb_tok = self.neighbor_enc(neighbors)  # (B, N_nb, D)
        map_tok = self.map_enc(map_polylines)  # (B, P_lanes, D)
        scene_kv = torch.cat([ego_tok, nb_tok, map_tok], dim=1)  # (B, 1 + N + P, D)

        attn_out, _ = self.scene_attn(ego_tok, scene_kv, scene_kv, need_weights=False)
        fused_ego = self.scene_norm(ego_tok + attn_out)  # (B, 1, D)

        # Decode K motion modes conditioned on fused ego + scene context
        queries = self.mode_queries.expand(bsz, -1, -1) + fused_ego  # (B, K, D)
        mode_ctx, _ = self.mode_attn(queries, scene_kv, scene_kv, need_weights=False)
        mode_feat = self.mode_norm(queries + mode_ctx)  # (B, K, D)

        mode_logits = self.mode_score_head(mode_feat).squeeze(-1)  # (B, K)
        raw = self.traj_head(mode_feat).view(bsz, self.num_modes, self.future_steps, 4)

        # Anchor mode predictions with smooth kinematic baseline + learned residual
        # Current velocity is at agent_hist[:, -1, 2:4]
        v0 = agent_hist[:, -1, 2:4]  # (B, 2)
        t_grid = torch.arange(
            1, self.future_steps + 1, device=agent_hist.device, dtype=agent_hist.dtype
        ) * 0.2
        cv_base = v0[:, None, None, :] * t_grid[None, None, :, None]  # (B, 1, T, 2)

        # Cumulative step residuals ensure smooth, physically plausible trajectories
        deltas = raw[..., :2]
        trajectories = cv_base + torch.cumsum(deltas * 0.25, dim=2)
        stds = 0.18 + F.softplus(raw[..., 2:4]) * 0.5
        stds = torch.clamp(stds, min=0.15, max=3.5)
        return mode_logits, trajectories, stds


def mtr_gmm_loss(
    mode_logits: torch.Tensor,
    trajectories: torch.Tensor,
    stds: torch.Tensor,
    gt_future: torch.Tensor,
) -> torch.Tensor:
    """Winner-Takes-All (WTA) Gaussian NLL + Smooth-L1 + mode classification loss."""
    # gt_future: (B, T, 2)
    diff = trajectories - gt_future[:, None, :, :]  # (B, K, T, 2)
    l2 = torch.linalg.norm(diff, dim=-1)  # (B, K, T)
    ade_per_mode = l2.mean(dim=-1)  # (B, K)
    fde_per_mode = l2[:, :, -1]  # (B, K)
    best_mode = torch.argmin(0.5 * ade_per_mode + 0.5 * fde_per_mode, dim=-1)  # (B,)

    bsz = gt_future.shape[0]
    batch_idx = torch.arange(bsz, device=gt_future.device)
    win_traj = trajectories[batch_idx, best_mode]  # (B, T, 2)
    win_std = stds[batch_idx, best_mode]  # (B, T, 2)

    reg_loss = F.smooth_l1_loss(win_traj, gt_future)
    nll = 0.5 * (((gt_future - win_traj) / win_std) ** 2 + 2.0 * torch.log(win_std)).mean()
    cls_loss = F.cross_entropy(mode_logits, best_mode)
    return reg_loss + 0.25 * nll + 0.5 * cls_loss
