"""Grow a jazz hand across practice days: transcription -> free-play discovery.

Every "day" runs one block of practice (either shedding a transcription by
repetition or improvising freely over a backing groove with the reference
masked off), saves a checkpoint, renders a standardized audition MP4 with
piano + upright bass + swing ride, and logs maturation metrics to
`journal/maturation.jsonl`.

Examples:
    # Default 6-day curriculum: 2 days shedding transcriptions -> 4 days free play
    python scripts/grow.py

    # Resume from a checkpoint and let it improvise freely on the Dorian vamp
    python scripts/grow.py --resume checkpoints/day_006.pt --mode discover --groove dorian_dm --days 5

    # Feed it a new transcription influence mid-life
    python scripts/grow.py --resume checkpoints/day_010.pt --mode transcribe --transcription guide_line --days 3
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jazzhand import music, practice
from jazzhand.agent import EmbodiedPolicy, PPOConfig, RecurrentPPO
from jazzhand.embodied_env import EmbodiedJazzEnv, render_audition


def collect_rollout(env: EmbodiedJazzEnv, trainer: RecurrentPPO, n_steps: int):
    obs_buf = np.zeros((n_steps, env.obs_dim), dtype=np.float32)
    act_buf = np.zeros((n_steps, env.act_dim), dtype=np.float32)
    logp_buf = np.zeros(n_steps, dtype=np.float32)
    rew_buf = np.zeros(n_steps, dtype=np.float32)
    done_buf = np.zeros(n_steps, dtype=np.float32)
    val_buf = np.zeros(n_steps, dtype=np.float32)

    obs, _ = env.reset()
    h = trainer.policy.init_hidden(1, trainer.device)
    ep_metrics = []

    for t in range(n_steps):
        a, logp, val, h = trainer.policy.act(obs, h, deterministic=False)
        nxt_obs, rew, term, trunc, info = env.step(a)
        done = term or trunc
        obs_buf[t] = obs
        act_buf[t] = a
        logp_buf[t] = logp
        rew_buf[t] = rew
        done_buf[t] = float(done)
        val_buf[t] = val
        obs = nxt_obs
        if done:
            if "metrics" in info:
                ep_metrics.append(info["metrics"])
            obs, _ = env.reset()
            h = trainer.policy.init_hidden(1, trainer.device)

    _, _, last_val, _ = trainer.policy.act(obs, h, deterministic=True)
    return (obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf,
            last_val, ep_metrics)


def make_policy_fn(trainer: RecurrentPPO, deterministic: bool = False):
    state = {"h": trainer.policy.init_hidden(1, trainer.device)}

    def fn(obs: np.ndarray) -> np.ndarray:
        a, _, _, h = trainer.policy.act(obs, state["h"],
                                        deterministic=deterministic)
        state["h"] = h
        return a

    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=6,
                    help="number of practice days to run")
    ap.add_argument("--steps-per-day", type=int, default=8192,
                    help="50 Hz control steps per practice day")
    ap.add_argument("--rollout", type=int, default=2048,
                    help="steps per PPO update")
    ap.add_argument("--mode", choices=["curriculum", "transcribe", "discover"],
                    default="curriculum")
    ap.add_argument("--groove", choices=list(music.GROOVES), default="ii_v_i_c")
    ap.add_argument("--transcription", choices=list(music.TRANSCRIPTIONS),
                    default="evans_comp")
    ap.add_argument("--resume", type=str, default=None,
                    help="checkpoint .pt to resume from")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--out-dir", type=str, default="out/maturation")
    ap.add_argument("--ckpt-dir", type=str, default="checkpoints")
    ap.add_argument("--journal", type=str, default="journal/maturation.jsonl")
    args = ap.parse_args()

    scorer = music.DiscoveryScorer()
    env = EmbodiedJazzEnv(
        hand="right", groove=args.groove,
        transcription=args.transcription, mode="transcribe",
        pyramidal=True, scorer=scorer,
    )
    audition_env = EmbodiedJazzEnv(
        hand="right", groove=args.groove,
        transcription=None, mode="discover",
        pyramidal=False, scorer=music.DiscoveryScorer(),
    )

    if args.resume:
        trainer = RecurrentPPO.load(args.resume, device=args.device)
        start_day = 1
        print(f"Resumed {args.resume} ({trainer.total_steps:,} steps)")
    else:
        policy = EmbodiedPolicy(env.obs_dim, env.act_dim, hidden=256)
        trainer = RecurrentPPO(policy, PPOConfig(), device=args.device)
        start_day = 1

    # Default curriculum: shed transcriptions first, then open-ended discovery
    schedule = [
        ("transcribe", "ii_v_i_c", "evans_comp"),
        ("transcribe", "ii_v_i_c", "guide_line"),
        ("discover",   "ii_v_i_c", None),
        ("discover",   "ii_v_i_c", None),
        ("discover",   "dorian_dm", None),
        ("discover",   "ii_v_i_c", None),
    ]

    for d_idx in range(args.days):
        day = start_day + d_idx
        if args.mode == "curriculum":
            mode, groove, trans = schedule[d_idx % len(schedule)]
        else:
            mode = args.mode
            groove = args.groove
            trans = args.transcription if mode == "transcribe" else None

        env.set_mode(mode, groove=groove, transcription=trans)
        t0 = time.time()
        n_updates = max(1, args.steps_per_day // args.rollout)
        stats = {}
        day_metrics = []
        for _ in range(n_updates):
            rollout = collect_rollout(env, trainer, args.rollout)
            stats = trainer.update(*rollout[:7])
            day_metrics.extend(rollout[7])

        elapsed = time.time() - t0
        sps = (n_updates * args.rollout) / max(1e-3, elapsed)

        ckpt_path = os.path.join(args.ckpt_dir, f"day_{day:03d}.pt")
        trainer.save(ckpt_path, meta={"day": day, "mode": mode, "groove": groove,
                                      "transcription": trans})

        # Always audition in FREE-PLAY discover mode over the standard groove
        # so you can watch its improvisation mature day-by-day!
        audition_env.set_mode("discover", groove=args.groove, transcription=None)
        if args.no_render:
            obs, _ = audition_env.reset(seed=100)
            pfn = make_policy_fn(trainer, deterministic=False)
            done = False
            while not done:
                obs, _, term, trunc, _ = audition_env.step(pfn(obs))
                done = term or trunc
            aud = audition_env.metrics()
            mp4 = None
        else:
            mp4 = os.path.join(args.out_dir, f"day_{day:03d}.mp4")
            aud = render_audition(
                audition_env, make_policy_fn(trainer, deterministic=False),
                mp4, seed=100,
            )

        mean_rew = (float(np.mean([m.total_reward for m in day_metrics]))
                    if day_metrics else 0.0)
        print(
            f"Day {day:03d} [{mode:10s} {trans or groove:10s}]  "
            f"steps={trainer.total_steps:,}  {sps:.0f} sps  "
            f"train_rew={mean_rew:+.1f}  "
            f"audition: onsets={aud.n_onsets} pitches={aud.unique_pitches} "
            f"vel={aud.mean_velocity:.2f} res={aud.resolutions} "
            f"novel={aud.novel_motifs} rew={aud.total_reward:+.1f}"
        )
        practice.journal(args.journal, {
            "day": day,
            "mode": mode,
            "groove": groove,
            "transcription": trans,
            "total_steps": trainer.total_steps,
            "sps": round(sps, 1),
            "train_reward": round(mean_rew, 3),
            "ppo": stats,
            "audition": dataclasses.asdict(aud),
            "checkpoint": ckpt_path,
            "video": mp4,
        })


if __name__ == "__main__":
    main()
