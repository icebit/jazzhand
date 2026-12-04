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

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence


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
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), -0.8))
        self.critic = nn.Linear(hidden, 1)

        # Small initial action outputs so Day 1 starts relaxed near neutral
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.05)
        nn.init.zeros_(self.actor_mean.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def update_obs_stats(self, obs_batch: np.ndarray) -> None:
        flat = obs_batch.reshape(-1, self.obs_dim)
        x = torch.as_tensor(flat, dtype=torch.float32,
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
        std = torch.exp(torch.clamp(self.actor_logstd, -2.5, 0.2)).expand_as(mean)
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
        # Return unclipped sample so PPO logp matches; caller clips for env.step
        a_np = a.squeeze(0).squeeze(0).cpu().numpy()
        return a_np, float(logp.item()), float(val.item()), hn

    @torch.no_grad()
    def act_batch(self, obs: np.ndarray, h: torch.Tensor,
                  deterministic: bool = False):
        """Batched step for N parallel envs. obs: (N, obs_dim), h: (1, N, hidden)."""
        x = torch.as_tensor(obs, dtype=torch.float32,
                            device=h.device).unsqueeze(1)   # (N, 1, obs_dim)
        mean, std, val, hn = self.forward_seq(x, h)
        if deterministic:
            a = mean
            logp = torch.zeros(obs.shape[0], device=h.device)
        else:
            dist = Normal(mean, std)
            a = dist.sample()
            logp = dist.log_prob(a).sum(dim=-1).squeeze(1)
        # Keep unclipped sample for exact PPO importance ratios!
        a_np = a.squeeze(1).cpu().numpy()
        return a_np, logp.cpu().numpy(), val.squeeze(1).cpu().numpy(), hn

    def init_hidden(self, batch_size: int = 1, device=None) -> torch.Tensor:
        dev = device or self.obs_mean.device
        return torch.zeros(1, batch_size, self.hidden, device=dev)


@dataclass
class PPOConfig:
    lr: float = 1.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.002
    vf_coef: float = 0.5
    kl_coef: float = 0.0
    max_grad_norm: float = 0.5
    epochs: int = 4
    seq_len: int = 64
    batch_seqs: int = 16


class RecurrentPPO:
    """Minimal, transparent GRU-PPO trainer supporting 1 or N parallel envs,
    plus optional KL-anchoring to a frozen BC motor prior."""

    def __init__(self, policy: EmbodiedPolicy, cfg: PPOConfig | None = None,
                 device: str = "cpu", ref_policy: EmbodiedPolicy | None = None):
        self.device = torch.device(device)
        self.policy = policy.to(self.device)
        self.cfg = cfg or PPOConfig()
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.lr)
        self.total_steps = 0
        self.meta: dict = {}
        self.ref_policy: EmbodiedPolicy | None = None
        if ref_policy is not None:
            self.set_ref_policy(ref_policy)

    def set_ref_policy(self, ref_policy: EmbodiedPolicy) -> None:
        ref = copy.deepcopy(ref_policy).to(self.device)
        ref.eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        self.ref_policy = ref

    def update(self, obs: np.ndarray, acts: np.ndarray, logps: np.ndarray,
               rews: np.ndarray, dones: np.ndarray, vals: np.ndarray,
               last_val: np.ndarray | float) -> dict:
        """Update policy from rollouts of shape (T, ...) or (T, N, ...)."""
        if obs.ndim == 2:
            # Single-env shape (T, D) -> promote to (T, 1, D)
            obs = obs[:, None, :]
            acts = acts[:, None, :]
            logps = logps[:, None]
            rews = rews[:, None]
            dones = dones[:, None]
            vals = vals[:, None]
            last_val = np.array([float(last_val)], dtype=np.float32)

        T, N_envs = rews.shape
        self.policy.update_obs_stats(obs)

        # Compute GAE independently per parallel env
        adv = np.zeros((T, N_envs), dtype=np.float32)
        gae = np.zeros(N_envs, dtype=np.float32)
        for t in reversed(range(T)):
            nxt_v = last_val if t == T - 1 else vals[t + 1]
            mask = 1.0 - dones[t]
            delta = rews[t] + self.cfg.gamma * nxt_v * mask - vals[t]
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * mask * gae
            adv[t] = gae
        ret = adv + vals
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Slice each env into fixed-length chunks for truncated BPTT: (B, L, ...)
        L = self.cfg.seq_len
        chunks_per_env = T // L
        if chunks_per_env == 0:
            return {"loss": 0.0, "vf_loss": 0.0, "entropy": 0.0}
        T_use = chunks_per_env * L
        total_chunks = chunks_per_env * N_envs

        def to_chunks(arr):
            # arr: (T, N_envs, *rest) -> (N_envs, chunks_per_env, L, *rest) -> (B, L, *rest)
            a = np.swapaxes(arr[:T_use], 0, 1)
            a = a.reshape(total_chunks, L, *arr.shape[2:])
            return torch.as_tensor(a, dtype=torch.float32, device=self.device)

        obs_c = to_chunks(obs)
        act_c = to_chunks(acts)
        logp_c = to_chunks(logps)
        adv_c = to_chunks(adv)
        ret_c = to_chunks(ret)

        losses, vf_losses, ents, kls = [], [], [], []
        for _ in range(self.cfg.epochs):
            perm = torch.randperm(total_chunks, device=self.device)
            for start in range(0, total_chunks, self.cfg.batch_seqs):
                idx = perm[start:start + self.cfg.batch_seqs]
                h0 = self.policy.init_hidden(len(idx), self.device)
                mean, std, v_pred, _ = self.policy.forward_seq(obs_c[idx], h0)
                dist = Normal(mean, std)
                new_logp = dist.log_prob(act_c[idx]).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1).mean()

                ratio = torch.exp(torch.clamp(new_logp - logp_c[idx], -10.0, 10.0))
                s1 = ratio * adv_c[idx]
                s2 = torch.clamp(ratio, 1 - self.cfg.clip_eps,
                                 1 + self.cfg.clip_eps) * adv_c[idx]
                pg_loss = -torch.min(s1, s2).mean()
                # Huber loss prevents huge return outliers from blowing up gradients
                vf_loss = F.smooth_l1_loss(v_pred, ret_c[idx], beta=5.0)
                loss = pg_loss + self.cfg.vf_coef * vf_loss - self.cfg.ent_coef * ent

                kl_val = 0.0
                if self.ref_policy is not None and self.cfg.kl_coef > 0.0:
                    with torch.no_grad():
                        r_mean, r_std, _, _ = self.ref_policy.forward_seq(obs_c[idx], h0)
                    kl = kl_divergence(dist, Normal(r_mean, r_std)).sum(dim=-1).mean()
                    loss = loss + self.cfg.kl_coef * kl
                    kl_val = float(kl.item())

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(),
                                         self.cfg.max_grad_norm)
                self.opt.step()
                losses.append(float(loss.item()))
                vf_losses.append(float(vf_loss.item()))
                ents.append(float(ent.item()))
                kls.append(kl_val)

        self.total_steps += T * N_envs
        return {
            "loss": round(float(np.mean(losses)), 4),
            "vf_loss": round(float(np.mean(vf_losses)), 4),
            "entropy": round(float(np.mean(ents)), 3),
            "kl": round(float(np.mean(kls)), 3),
        }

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
    def load(cls, path: str, device: str = "cpu",
             cfg: PPOConfig | None = None,
             load_opt: bool = True) -> "RecurrentPPO":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        pol = EmbodiedPolicy(ckpt["obs_dim"], ckpt["act_dim"], ckpt["hidden"])
        pol.load_state_dict(ckpt["policy"])
        trainer = cls(pol, cfg=cfg, device=device)
        if load_opt and "opt" in ckpt:
            trainer.opt.load_state_dict(ckpt["opt"])
            if cfg is not None:
                for pg in trainer.opt.param_groups:
                    pg["lr"] = cfg.lr
        trainer.total_steps = ckpt.get("total_steps", 0)
        trainer.meta = ckpt.get("meta", {})
        return trainer
