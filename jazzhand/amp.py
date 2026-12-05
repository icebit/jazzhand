"""Adversarial Jazz Phrase Discriminator (AMP in expressive event space).

Trains a compact GRU discriminator on real 4-bar jazz piano phrases from
`data/midis/` vs. the physical Shadow Hand's free-play episodes. Uses the
LSGAN + R1 gradient-penalty objective from Adversarial Motion Priors (Peng et
al.), giving a smooth, bounded style reward in [0, 1] that captures swing
timing, melodic contour, chord/line mixing, dynamics, and space.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn

FEAT_DIM = 8
MAX_EVENTS = 64


def encode_phrase(events: list[tuple[float, float, int, float]],
                  max_len: int = MAX_EVENTS) -> tuple[np.ndarray, int]:
    """Encode (beat, dur_beats, midi, vel) into a key-invariant (max_len, 8) array."""
    arr = np.zeros((max_len, FEAT_DIM), dtype=np.float32)
    if not events:
        return arr, 0
    evs = sorted(events, key=lambda x: (x[0], x[2]))[:max_len]
    midis = np.array([e[2] for e in evs], dtype=np.float32)
    mean_m = float(np.mean(midis))

    # Count simultaneous notes (within 0.08 beats) to capture chord vs. line texture
    beats = [e[0] for e in evs]
    chord_sizes = []
    for i, b in enumerate(beats):
        c = sum(1 for bj in beats if abs(bj - b) <= 0.08)
        chord_sizes.append(min(c, 4))

    prev_b = evs[0][0]
    prev_m = evs[0][2]
    for i, (b, dur, m, vel) in enumerate(evs):
        bf = b % 1.0
        dt = min(max(0.0, b - prev_b), 2.0) / 2.0
        iv = float(np.clip((m - prev_m) / 12.0, -1.0, 1.0))
        arr[i, 0] = float(np.clip((m - mean_m) / 12.0, -2.0, 2.0))
        arr[i, 1] = iv
        arr[i, 2] = float(np.sin(2.0 * np.pi * bf))
        arr[i, 3] = float(np.cos(2.0 * np.pi * bf))
        arr[i, 4] = dt
        arr[i, 5] = float(min(max(0.05, dur), 2.0) / 2.0)
        arr[i, 6] = float(np.clip(vel, 0.0, 1.0))
        arr[i, 7] = chord_sizes[i] / 4.0
        prev_b, prev_m = b, m
    return arr, len(evs)


class JazzDiscriminator(nn.Module):
    """Compact temporal Conv1D discriminator scoring 4-bar expressive event streams.

    Uses Conv1D + masked mean/max pooling (instead of cuDNN RNN) so R1 gradient
    penalties (double backward) work cleanly on CPU, MPS, and CUDA.
    """

    def __init__(self, feat_dim: int = FEAT_DIM, hidden: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(feat_dim, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F), lengths: (B,) -> logits (B,) in R (real ~ +1, fake ~ -1)."""
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)   # (B, T, hidden)
        T = x.shape[1]
        mask = (torch.arange(T, device=x.device)[None, :] < lengths[:, None])
        m_f = mask.float().unsqueeze(-1)
        denom = torch.clamp(m_f.sum(dim=1), min=1.0)
        mean_pool = (h * m_f).sum(dim=1) / denom
        h_masked = h.masked_fill(~mask.unsqueeze(-1), -1e4)
        max_pool = h_masked.max(dim=1).values
        feat = torch.cat([mean_pool, max_pool], dim=-1)
        return self.head(feat).squeeze(-1)


class JazzAMP:
    """Manages real jazz MIDI corpus, discriminator updates, and AMP style scoring."""

    def __init__(self, real_phrases: list[list[tuple[float, float, int, float]]],
                 device: str = "cpu", lr: float = 3e-4, gp_weight: float = 5.0):
        self.device = torch.device(device)
        self.gp_weight = gp_weight
        self.net = JazzDiscriminator().to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.rng = np.random.default_rng(0)

        # Pre-encode all real jazz phrases once
        enc = [encode_phrase(p) for p in real_phrases if len(p) >= 6]
        if enc:
            self.real_x = np.stack([e[0] for e in enc], axis=0)
            self.real_len = np.array([e[1] for e in enc], dtype=np.int64)
        else:
            self.real_x = np.zeros((0, MAX_EVENTS, FEAT_DIM), dtype=np.float32)
            self.real_len = np.zeros((0,), dtype=np.int64)

        # Replay buffer of recent fake (policy) episodes for stable discriminator training
        self.fake_buf: deque[tuple[np.ndarray, int]] = deque(maxlen=256)

    @property
    def enabled(self) -> bool:
        return len(self.real_x) >= 4

    @torch.no_grad()
    def score(self, events: list[tuple[float, float, int, float]]) -> float:
        """Returns AMP style reward in [0, 1] for one completed episode."""
        if not self.enabled or len(events) < 4:
            return 0.0
        self.net.eval()
        arr, ln = encode_phrase(events)
        x = torch.as_tensor(arr[None], dtype=torch.float32, device=self.device)
        l = torch.as_tensor([ln], dtype=torch.long, device=self.device)
        logit = float(self.net(x, l).item())
        return float(max(0.0, 1.0 - 0.25 * (logit - 1.0) ** 2))

    def add_fake(self, events: list[tuple[float, float, int, float]]) -> None:
        if len(events) >= 2:
            self.fake_buf.append(encode_phrase(events))

    def update(self, steps: int = 1, batch_size: int = 32,
               max_gap: float = 1.0, noise_std: float = 0.06) -> dict:
        """Update discriminator with adaptive throttling + instance noise + label smoothing.

        Pauses gradient steps whenever (d_real - d_fake) >= max_gap so the
        discriminator cannot saturate to +1/-1 and starve the policy of gradients.
        """
        if not self.enabled or len(self.fake_buf) < 8:
            return {"amp_loss": 0.0, "d_real": 0.0, "d_fake": 0.0}
        self.net.train()
        losses, drs, dfs = [], [], []
        fake_list = list(self.fake_buf)
        for _ in range(steps):
            bs = min(batch_size, len(self.real_x), len(fake_list))
            ri = self.rng.integers(0, len(self.real_x), size=bs)
            fi = self.rng.integers(0, len(fake_list), size=bs)

            r_np = self.real_x[ri] + self.rng.normal(
                0.0, noise_std, size=self.real_x[ri].shape).astype(np.float32)
            f_raw = np.stack([fake_list[i][0] for i in fi])
            f_np = f_raw + self.rng.normal(
                0.0, noise_std, size=f_raw.shape).astype(np.float32)

            rx = torch.tensor(r_np, dtype=torch.float32,
                              device=self.device, requires_grad=True)
            rl = torch.as_tensor(self.real_len[ri], dtype=torch.long, device=self.device)
            fx = torch.as_tensor(f_np, dtype=torch.float32, device=self.device)
            fl = torch.as_tensor([fake_list[i][1] for i in fi],
                                 dtype=torch.long, device=self.device)

            d_real = self.net(rx, rl)
            d_fake = self.net(fx, fl)
            dr_m = float(d_real.mean().item())
            df_m = float(d_fake.mean().item())
            drs.append(dr_m)
            dfs.append(df_m)

            # Adaptive throttling: if discriminator is already easily winning, skip step
            if dr_m - df_m >= max_gap:
                losses.append(0.0)
                continue

            # Label smoothing (+0.9 / -0.9) + R1 gradient penalty
            loss_real = ((d_real - 0.9) ** 2).mean()
            loss_fake = ((d_fake + 0.9) ** 2).mean()
            grads = torch.autograd.grad(
                outputs=d_real.sum(), inputs=rx, create_graph=True)[0]
            gp = grads.pow(2).reshape(bs, -1).sum(dim=1).mean()
            loss = 0.5 * (loss_real + loss_fake) + self.gp_weight * gp

            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
            losses.append(float(loss.item()))

        return {
            "amp_loss": round(float(np.mean(losses)), 4),
            "d_real": round(float(np.mean(drs)), 3),
            "d_fake": round(float(np.mean(dfs)), 3),
        }

    def state_dict(self) -> dict:
        return {"net": self.net.state_dict(), "opt": self.opt.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        if "net" in state:
            self.net.load_state_dict(state["net"])
        if "opt" in state:
            self.opt.load_state_dict(state["opt"])
