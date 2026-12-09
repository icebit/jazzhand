"""Embodied Action-Chunking Flow-Matching Transformer (Jazzhand v2).

One unified sensorimotor network (~11M params):
  - Input:  sequence of egocentric embodied observations at chunk boundaries
            (1 token = CHUNK_SIZE=10 steps = 200 ms -> 50 tokens = 10 full
            seconds / 16 beats of exact causal self-attention memory!).
  - Output: Conditional Flow-Matching head predicting continuous 200 ms
            5-finger motor trajectories (10 x 25 actions) in 8 Euler steps.
  - Why Flow Matching instead of MSE? Free jazz improvisation is multimodal
    (many hip continuations exist at every bar). Flow Matching samples a
    crisp, committed 5-finger phrase instead of averaging them into mush.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHUNK_SIZE = 10   # 10 steps at 50 Hz = 200 ms per Transformer token


class _SinusoidalTime(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device).float() / max(1, half - 1)
        )
        ang = t[:, None] * freqs[None, :]
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class EmbodiedJazzTransformer(nn.Module):
    """Causal Action-Chunking Transformer with Conditional Flow-Matching head."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        chunk_size: int = CHUNK_SIZE,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        max_tokens: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.chunk_size = chunk_size
        self.chunk_dim = chunk_size * act_dim
        self.d_model = d_model
        self.max_tokens = max_tokens

        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

        self.obs_proj = nn.Sequential(
            nn.Linear(obs_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, max_tokens, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.ln_out = nn.LayerNorm(d_model)

        # Conditional Flow-Matching velocity predictor v_theta(x_t, t, ctx)
        self.t_emb = nn.Sequential(
            _SinusoidalTime(128),
            nn.Linear(128, d_model),
            nn.SiLU(),
        )
        self.x_proj = nn.Linear(self.chunk_dim, d_model)
        self.flow_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, self.chunk_dim),
        )

    def set_obs_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.obs_mean.copy_(torch.as_tensor(mean, dtype=torch.float32,
                                            device=self.obs_mean.device))
        self.obs_std.copy_(torch.as_tensor(np.maximum(std, 1e-3), dtype=torch.float32,
                                           device=self.obs_std.device))

    def encode_context(self, obs_seq: torch.Tensor) -> torch.Tensor:
        """obs_seq: (B, S, obs_dim) -> causal context (B, S, d_model)."""
        B, S, _ = obs_seq.shape
        x = torch.clamp((obs_seq - self.obs_mean) / self.obs_std, -6.0, 6.0)
        h = self.obs_proj(x) + self.pos_emb[:, :S, :]
        mask = torch.triu(torch.ones(S, S, device=obs_seq.device, dtype=torch.bool), diagonal=1)
        h = self.transformer(h, mask=mask)
        return self.ln_out(h)

    def predict_velocity(self, x_t: torch.Tensor, t: torch.Tensor,
                         ctx: torch.Tensor) -> torch.Tensor:
        """x_t: (N, chunk_dim), t: (N,), ctx: (N, d_model) -> v: (N, chunk_dim)."""
        h_in = self.x_proj(x_t) + self.t_emb(t)
        return self.flow_mlp(torch.cat([h_in, ctx], dim=-1))

    def flow_loss(self, obs_seq: torch.Tensor, act_chunks: torch.Tensor) -> torch.Tensor:
        """Conditional Flow-Matching loss over (B, S, chunk_size, act_dim)."""
        B, S, _, _ = act_chunks.shape
        ctx = self.encode_context(obs_seq).reshape(B * S, self.d_model)
        x1 = act_chunks.reshape(B * S, self.chunk_dim)
        x0 = torch.randn_like(x1)
        t = torch.rand(B * S, device=x1.device)
        x_t = (1.0 - t[:, None]) * x0 + t[:, None] * x1
        v_target = x1 - x0
        v_pred = self.predict_velocity(x_t, t, ctx)
        return F.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def sample_chunk(self, obs_history: torch.Tensor, steps: int = 8,
                     temp: float = 0.75,
                     uncond_history: torch.Tensor | None = None,
                     cfg_scale: float = 1.0) -> np.ndarray:
        """Integrate flow from noise -> (chunk_size, act_dim) smooth action chunk.

        When `uncond_history` is provided and `cfg_scale > 1.0`, applies
        Classifier-Free Guidance: v = v_uncond + cfg_scale * (v_cond - v_uncond)
        to lock free-play phrasing tightly onto the live backing harmony.
        """
        self.eval()
        if obs_history.shape[1] > self.max_tokens:
            obs_history = obs_history[:, -self.max_tokens:, :]
        ctx_c = self.encode_context(obs_history)[:, -1, :]
        use_cfg = (uncond_history is not None and cfg_scale > 1.0)
        if use_cfg:
            if uncond_history.shape[1] > self.max_tokens:
                uncond_history = uncond_history[:, -self.max_tokens:, :]
            ctx_u = self.encode_context(uncond_history)[:, -1, :]

        x = torch.randn(1, self.chunk_dim, device=ctx_c.device) * temp
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((1,), i * dt, device=ctx_c.device)
            v_c = self.predict_velocity(x, t, ctx_c)
            if use_cfg:
                v_u = self.predict_velocity(x, t, ctx_u)
                v = v_u + cfg_scale * (v_c - v_u)
            else:
                v = v_c
            x = x + dt * v
        return torch.clamp(x, -1.0, 1.0).view(self.chunk_size, self.act_dim).cpu().numpy()

    def save(self, path: str, meta: dict | None = None) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "chunk_size": self.chunk_size,
            "d_model": self.d_model,
            "max_tokens": self.max_tokens,
            "state_dict": self.state_dict(),
            "meta": meta or {},
        }, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "EmbodiedJazzTransformer":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = cls(
            obs_dim=ckpt["obs_dim"],
            act_dim=ckpt["act_dim"],
            chunk_size=ckpt["chunk_size"],
            d_model=ckpt["d_model"],
            max_tokens=ckpt["max_tokens"],
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        return model
