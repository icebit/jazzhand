"""Pretrain EmbodiedPolicy with clean physical piano motor priors (Behavior Cloning).

Uses the existing IK planner ONLY to generate clean physical demonstrations of
the starter transcriptions inside EmbodiedJazzEnv, trains the unified recurrent
policy to reproduce them (including 25% conditional dropout of the reference
channel so it also plays cleanly in free-play mode), and then discards IK.

After pretraining, `grow.py --bc-prior checkpoints/bc_prior.pt` starts Day 1
with real pianist hand posture and uses a KL tether to the frozen BC prior so
open-ended discovery never collapses back into a deformed claw.

Usage:
    python3 scripts/pretrain_bc.py
    python3 scripts/pretrain_bc.py --epochs 40 --rollouts-per-phrase 6
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jazzhand import ik, music
from jazzhand.embodied_env import EmbodiedJazzEnv, render_audition

PRESS_T = 0.07
RELEASE_T = 0.05
TRAVEL_LIFT = 0.020


def _smooth(a, b, s):
    s = float(np.clip(s, 0.0, 1.0))
    s = s * s * (3.0 - 2.0 * s)
    return a + (b - a) * s


def group_transcription_hits(trans: music.Transcription) -> list[tuple[float, float, list[int]]]:
    """Group simultaneous NoteEvents into (beat, dur, sorted_midis) chords."""
    buckets: dict[int, list[music.NoteEvent]] = defaultdict(list)
    for ev in trans.notes:
        buckets[round(ev.beat * 100)].append(ev)
    hits = []
    for key in sorted(buckets):
        evs = buckets[key]
        beat = evs[0].beat
        dur = max(e.dur for e in evs)
        notes = sorted({e.midi for e in evs})
        hits.append((beat, dur, notes))
    return hits


def plan_transcription(env: EmbodiedJazzEnv, trans: music.Transcription,
                       kin: ik.HandKinematics, plan_cache: dict):
    """Plan IK hover/press poses for every hit in a looping 16-beat episode."""
    raw_hits = group_transcription_hits(trans)
    # Repeat hits across episode_beats
    hits = []
    rep = 0
    while rep * trans.length_beats < env.episode_beats - 1e-6:
        offset = rep * trans.length_beats
        for b, d, ns in raw_hits:
            if offset + b < env.episode_beats - 1e-6:
                hits.append((offset + b, d, ns))
        rep += 1

    plans = []
    prev_u = None
    for _, _, notes in hits:
        key = tuple(notes)
        if key not in plan_cache:
            plan_cache[key] = ik.plan_chord(kin, notes, prev_u)
        p = plan_cache[key]
        plans.append(p)
        prev_u = p.u_press
    return hits, plans


def desired_pose(t: float, hits, plans, spb: float, u_neutral: np.ndarray,
                 iz: int) -> np.ndarray:
    """Piecewise-smooth desired actuator target u_des(t) for one hand."""
    if not hits:
        return u_neutral.copy()
    starts = [b * spb for b, _, _ in hits]
    ends = [(b + d) * spb for b, d, _ in hits]
    nxt = next((k for k, s in enumerate(starts) if s - PRESS_T > t), None)
    cur = max((k for k, s in enumerate(starts) if s - PRESS_T <= t), default=None)

    if cur is not None:
        p = plans[cur]
        s, e = starts[cur], ends[cur]
        if t < s:
            return _smooth(p.u_hover, p.u_press, (t - (s - PRESS_T)) / PRESS_T)
        if t < e:
            return p.u_press
        if t < e + RELEASE_T:
            return _smooth(p.u_press, p.u_hover, (t - e) / RELEASE_T)
        if nxt is not None:
            t0, t1 = e + RELEASE_T, starts[nxt] - PRESS_T
            frac = np.clip((t - t0) / max(t1 - t0, 1e-3), 0.0, 1.0)
            u = _smooth(p.u_hover, plans[nxt].u_hover, frac)
            u[iz] += TRAVEL_LIFT * np.sin(np.pi * frac)
            return u
        return p.u_hover
    if nxt is not None:
        return plans[nxt].u_hover
    return u_neutral.copy()


def collect_demos(env: EmbodiedJazzEnv, rollouts_per_phrase: int = 5,
                  seed: int = 0) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Roll out IK trajectories inside EmbodiedJazzEnv to gather (obs, act) demos."""
    kin = ik.HandKinematics(env.scene, env.hand)
    iz = env.act_names.index(f"{env.hand}_A_slide_z")
    plan_cache: dict = {}
    rng = np.random.default_rng(seed)

    obs_seqs: list[np.ndarray] = []
    act_seqs: list[np.ndarray] = []
    ref_dim = 1 + 2 * env.n_keys   # [has_ref, active, upcoming] at end of obs

    for name, trans in music.TRANSCRIPTIONS.items():
        env.set_mode("transcribe", groove=trans.groove, transcription=name)
        hits, plans = plan_transcription(env, trans, kin, plan_cache)
        spb = 60.0 / env.groove.bpm
        onsets_list = []

        for r_idx in range(rollouts_per_phrase):
            obs, _ = env.reset(seed=int(rng.integers(0, 100_000)))
            # Conditional dropout: 25% of rollouts mask out the reference channel
            # so the exact same network learns clean free-play gestures too!
            drop_ref = (r_idx % 4 == 3)
            noise_std = 0.0 if r_idx == 0 else 0.08

            ep_obs, ep_act = [], []
            done = False
            while not done:
                u_des = desired_pose(env.t, hits, plans, spb, env.u_neutral, iz)
                u_des = np.clip(u_des, env.lo_ctrl, env.hi_ctrl)
                # Invert EMA filter so a_expert drives env.u_cur smoothly to u_des
                u_target = env.u_cur + (u_des - env.u_cur) / env.ctrl_alpha
                a_hand = np.clip(
                    (u_target - env.u_neutral) / np.maximum(1e-4, env.ctrl_half),
                    -1.0, 1.0,
                )
                a_expert = np.concatenate([a_hand, [-0.8]]).astype(np.float32)

                o_store = obs.copy()
                if drop_ref:
                    o_store[-ref_dim:] = 0.0
                ep_obs.append(o_store)
                ep_act.append(a_expert)

                # DAgger-style small execution noise teaches posture recovery
                a_exec = a_expert
                if noise_std > 0.0:
                    a_exec = np.clip(
                        a_expert + rng.normal(0.0, noise_std, size=env.act_dim),
                        -1.0, 1.0,
                    )
                obs, _, term, trunc, info = env.step(a_exec)
                done = term or trunc

            obs_seqs.append(np.stack(ep_obs, axis=0))
            act_seqs.append(np.stack(ep_act, axis=0))
            onsets_list.append(info["metrics"].n_onsets)

        print(f"  Planned & collected '{name}': {rollouts_per_phrase} rollouts, "
              f"mean onsets={np.mean(onsets_list):.1f}, len={len(obs_seqs[-1])} steps")

    return obs_seqs, act_seqs


def train_bc(obs_seqs: list[np.ndarray], act_seqs: list[np.ndarray],
             obs_dim: int, act_dim: int, epochs: int = 35,
             seq_len: int = 64, batch_size: int = 16, lr: float = 1e-3,
             device: str = "cpu"):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from jazzhand.agent import EmbodiedPolicy, PPOConfig, RecurrentPPO

    dev = torch.device(device)
    policy = EmbodiedPolicy(obs_dim, act_dim, hidden=256).to(dev)
    all_obs = np.concatenate(obs_seqs, axis=0)
    policy.update_obs_stats(all_obs)

    # Slice episodes into overlapping seq_len chunks for GRU training
    o_chunks, a_chunks = [], []
    stride = seq_len // 2
    for o_ep, a_ep in zip(obs_seqs, act_seqs):
        for start in range(0, len(o_ep) - seq_len + 1, stride):
            o_chunks.append(o_ep[start:start + seq_len])
            a_chunks.append(a_ep[start:start + seq_len])
    O = torch.as_tensor(np.stack(o_chunks, axis=0), dtype=torch.float32, device=dev)
    A = torch.as_tensor(np.stack(a_chunks, axis=0), dtype=torch.float32, device=dev)
    print(f"Training BC on {len(O)} sequences ({len(all_obs):,} steps) for {epochs} epochs...")

    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(O), device=dev)
        losses = []
        for s in range(0, len(O), batch_size):
            idx = perm[s:s + batch_size]
            h0 = policy.init_hidden(len(idx), dev)
            mean, _, _, _ = policy.forward_seq(O[idx], h0)
            loss = F.mse_loss(mean, A[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  epoch {ep:3d}/{epochs}  mse={np.mean(losses):.5f}")

    # Crisp starting exploration std (~0.33) so RL explores smoothly around pianist posture
    with torch.no_grad():
        policy.actor_logstd.fill_(-1.1)

    return RecurrentPPO(policy, PPOConfig(), device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts-per-phrase", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out", type=str, default="checkpoints/bc_prior.pt")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    env = EmbodiedJazzEnv(hand="right", pyramidal=False)
    print("Collecting physical IK demonstrations...")
    obs_seqs, act_seqs = collect_demos(
        env, rollouts_per_phrase=args.rollouts_per_phrase)
    trainer = train_bc(
        obs_seqs, act_seqs, env.obs_dim, env.act_dim,
        epochs=args.epochs, lr=args.lr, device=args.device,
    )
    trainer.save(args.out, meta={
        "run": "bc_prior", "day": 0, "mode": "bc",
        "phrases": list(music.TRANSCRIPTIONS.keys()),
    })
    print(f"Saved BC motor prior to {args.out} ({time.time() - t0:.1f}s)")

    if not args.no_render:
        def make_fn():
            st = {"h": trainer.policy.init_hidden(1, trainer.device)}
            def fn(obs):
                a, _, _, h = trainer.policy.act(obs, st["h"], deterministic=True)
                st["h"] = h
                return a
            return fn

        os.makedirs("out/runs/bc_prior", exist_ok=True)
        env.set_mode("transcribe", groove="ii_v_i_c", transcription="evans_comp")
        m1 = render_audition(env, make_fn(), "out/runs/bc_prior/evans_comp.mp4", seed=100)
        print("BC audition (transcribe evans_comp):", m1)

        env.set_mode("discover", groove="ii_v_i_c", transcription=None)
        m2 = render_audition(env, make_fn(), "out/runs/bc_prior/free_play.mp4", seed=100)
        print("BC audition (free play, no ref):", m2)


if __name__ == "__main__":
    main()
