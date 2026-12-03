"""Unified recurrent sensorimotor policy (GRU Actor-Critic + PPO).

One network carries both the rhythmic/harmonic context (in its GRU hidden state)
and the 50 Hz continuous finger/wrist/pedal control. The exact same weights
train in `transcribe` mode (conditioning muscle memory through repetition) and
then continue in `discover` mode (free improvisation with the reference channel
masked off).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


class EmbodiedPolicy(nn.Module):
    """Recurrent GRU Actor-Critic with running observation normalisation."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden

        # Running obs stats stored as buffers so checkpoints are self-contained
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_var", torch.ones(obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))

        self.enc = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.actor_mean = nn.Linear(hidden, act_dim)
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), -0.6))
        self.critic = nn.Linear(hidden, 1)

        # Small initial action outputs so Day 1 starts gently instead of thrashing
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.05)
        nn.init.zeros_(self.actor_mean.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def update_obs_stats(self, obs_batch: np.ndarray) -> None:
        x = torch.as_tensor(obs_batch, dtype=torch.float32,
                            device=self.obs_mean.device)
        b_mean = x.mean(dim=0)
        b_var = x.var(dim=0, unbiased=False)
        b_n = float(x.shape[0])
        tot = self.obs_count + b_n
        delta = b_mean - self.obs_mean
        self.obs_mean.copy_(self.obs_mean + delta * (b_n / tot))
        m_a = self.obs_var * self.obs_count
        m_b = b_var * b_n
        m2 = m_a + m_b + delta.pow(2) * (self.obs_count * b_n / tot)
        self.obs_var.copy_(m2 / tot)
        self.obs_count.copy_(tot)

    def norm_obs(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.obs_mean) / torch.sqrt(self.obs_var + 1e-5),
                           -6.0, 6.0)

    def forward_seq(self, obs: torch.Tensor, h0: torch.Tensor):
        """obs: (B, T, obs_dim), h0: (1, B, hidden) -> (mean, std, value, hn)."""
        z = self.enc(self.norm_obs(obs))
        out, hn = self.gru(z, h0)
        mean = torch.tanh(self.actor_mean(out))
        std = torch.exp(torch.clamp(self.actor_logstd, -2.5, 0.5)).expand_as(mean)
        val = self.critic(out).squeeze(-1)
        return mean, std, val, hn

    @torch.no_grad()
    def act(self, obs: np.ndarray, h: torch.Tensor,
            deterministic: bool = False):
        x = torch.as_tensor(obs, dtype=torch.float32,
                            device=h.device).view(1, 1, -1)
        mean, std, val, hn = self.forward_seq(x, h)
        if deterministic:
            a = mean
            logp = torch.zeros(1, device=h.device)
        else:
            dist = Normal(mean, std)
            a = dist.sample()
            logp = dist.log_prob(a).sum(dim=-1)
        a_np = np.clip(a.squeeze(0).squeeze(0).cpu().numpy(), -1.0, 1.0)
        return a_np, float(logp.item()), float(val.item()), hn

    def init_hidden(self, batch_size: int = 1, device=None) -> torch.Tensor:
        dev = device or self.obs_mean.device
        return torch.zeros(1, batch_size, self.hidden, device=dev)


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.992
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.015
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    epochs: int = 4
    seq_len: int = 64
    batch_seqs: int = 8


class RecurrentPPO:
    """Minimal, transparent GRU-PPO trainer for EmbodiedPolicy."""

    def __init__(self, policy: EmbodiedPolicy, cfg: PPOConfig | None = None,
                 device: str = "cpu"):
        self.device = torch.device(device)
        self.policy = policy.to(self.device)
        self.cfg = cfg or PPOConfig()
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.lr)
        self.total_steps = 0

    def update(self, obs: np.ndarray, acts: np.ndarray, logps: np.ndarray,
               rews: np.ndarray, dones: np.ndarray, vals: np.ndarray,
               last_val: float) -> dict:
        """Update policy from one contiguous rollout of length T."""
        T = len(rews)
        self.policy.update_obs_stats(obs)

        # Compute GAE advantages
        adv = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            nxt_v = last_val if t == T - 1 else vals[t + 1]
            mask = 0.0 if dones[t] else 1.0
            delta = rews[t] + self.cfg.gamma * nxt_v * mask - vals[t]
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * mask * gae
            adv[t] = gae
        ret = adv + vals
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Slice into fixed-length chunks for truncated BPTT
        L = self.cfg.seq_len
        n_chunks = T // L
        if n_chunks == 0:
            return {"loss": 0.0, "entropy": 0.0}
        N = n_chunks * L

        def to_chunks(arr):
            t = torch.as_tensor(arr[:N], dtype=torch.float32, device=self.device)
            return t.view(n_chunks, L, *arr.shape[1:])

        obs_c = to_chunks(obs)
        act_c = to_chunks(acts)
        logp_c = to_chunks(logps)
        adv_c = to_chunks(adv)
        ret_c = to_chunks(ret)

        losses, ents = [], []
        for _ in range(self.cfg.epochs):
            perm = torch.randperm(n_chunks, device=self.device)
            for start in range(0, n_chunks, self.cfg.batch_seqs):
                idx = perm[start:start + self.cfg.batch_seqs]
                h0 = self.policy.init_hidden(len(idx), self.device)
                mean, std, v_pred, _ = self.policy.forward_seq(obs_c[idx], h0)
                dist = Normal(mean, std)
                new_logp = dist.log_prob(act_c[idx]).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1).mean()

                ratio = torch.exp(new_logp - logp_c[idx])
                s1 = ratio * adv_c[idx]
                s2 = torch.clamp(ratio, 1 - self.cfg.clip_eps,
                                 1 + self.cfg.clip_eps) * adv_c[idx]
                pg_loss = -torch.min(s1, s2).mean()
                vf_loss = 0.5 * (v_pred - ret_c[idx]).pow(2).mean()
                loss = pg_loss + self.cfg.vf_coef * vf_loss - self.cfg.ent_coef * ent

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(),
                                         self.cfg.max_grad_norm)
                self.opt.step()
                losses.append(float(loss.item()))
                ents.append(float(ent.item()))

        self.total_steps += T
        return {"loss": round(float(np.mean(losses)), 4),
                "entropy": round(float(np.mean(ents)), 3)}

    def save(self, path: str, meta: dict | None = None) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "obs_dim": self.policy.obs_dim,
            "act_dim": self.policy.act_dim,
            "hidden": self.policy.hidden,
            "policy": self.policy.state_dict(),
            "opt": self.opt.state_dict(),
            "total_steps": self.total_steps,
            "meta": meta or {},
        }, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "RecurrentPPO":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        pol = EmbodiedPolicy(ckpt["obs_dim"], ckpt["act_dim"], ckpt["hidden"])
        pol.load_state_dict(ckpt["policy"])
        trainer = cls(pol, device=device)
        trainer.opt.load_state_dict(ckpt["opt"])
        trainer.total_steps = ckpt.get("total_steps", 0)
        return trainer
