"""Grow a jazz hand across practice days: transcription -> free-play discovery.

Runs N simulated hands in parallel across your CPU cores, pools their
experience into one unified recurrent policy, and after every practice "day"
saves a checkpoint, renders a standardized free-play audition MP4 (piano +
walking bass + swing ride), and appends metrics to `journal/maturation.jsonl`.

Examples:
    # Default 6-day curriculum using parallel CPU cores
    python scripts/grow.py

    # Longer growth run: 20 days x 64k steps (~1.3M steps, ~7 hours of piano!)
    python scripts/grow.py --days 20 --steps-per-day 65536 --envs 6

    # Resume from a checkpoint and let it improvise freely on the Dorian vamp
    python scripts/grow.py --resume checkpoints/day_006.pt --mode discover --groove dorian_dm --days 5

    # Feed it a new transcription influence mid-life
    python scripts/grow.py --resume checkpoints/day_010.pt --mode transcribe --transcription guide_line --days 3
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jazzhand import midi_io, music, practice
from jazzhand.agent import EmbodiedPolicy, PPOConfig, RecurrentPPO
from jazzhand.amp import JazzAMP
from jazzhand.embodied_env import EmbodiedJazzEnv, render_audition
from jazzhand.vec_env import VecEmbodiedEnv


def _git_short_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
        return out or "nogit"
    except Exception:
        return "nogit"


def _update_latest_symlink(parent_dir: str, run_id: str) -> None:
    os.makedirs(parent_dir, exist_ok=True)
    link = os.path.join(parent_dir, "latest")
    try:
        if os.path.islink(link) or os.path.exists(link):
            os.remove(link)
        os.symlink(run_id, link)
    except OSError:
        pass


def collect_rollout_vec(envs: VecEmbodiedEnv, trainer: RecurrentPPO,
                        steps_per_env: int, obs: np.ndarray, h,
                        amp: JazzAMP | None = None, amp_weight: float = 0.0):
    N = envs.n_envs
    L = trainer.cfg.seq_len
    n_chunks = max(1, steps_per_env // L)
    obs_buf = np.zeros((steps_per_env, N, envs.obs_dim), dtype=np.float32)
    act_buf = np.zeros((steps_per_env, N, envs.act_dim), dtype=np.float32)
    logp_buf = np.zeros((steps_per_env, N), dtype=np.float32)
    rew_buf = np.zeros((steps_per_env, N), dtype=np.float32)
    done_buf = np.zeros((steps_per_env, N), dtype=np.float32)
    trunc_buf = np.zeros((steps_per_env, N), dtype=np.float32)
    boot_buf = np.zeros((steps_per_env, N), dtype=np.float32)
    val_buf = np.zeros((steps_per_env, N), dtype=np.float32)
    h_inits = np.zeros((n_chunks, N, trainer.policy.hidden), dtype=np.float32)
    ep_metrics = []
    amp_scores = []

    for t in range(steps_per_env):
        if t % L == 0 and (t // L) < n_chunks:
            h_inits[t // L] = h.squeeze(0).detach().cpu().numpy()
        acts, logps, vals, h = trainer.policy.act_batch(obs, h, deterministic=False)
        nxt_obs, rews, dones, infos = envs.step(acts)
        obs_buf[t] = obs
        act_buf[t] = acts
        logp_buf[t] = logps
        rew_buf[t] = rews
        done_buf[t] = dones
        val_buf[t] = vals
        obs = nxt_obs
        for i in range(N):
            info = infos[i]
            # Dense sliding-window AMP reward (every ~4 new onsets during discover)
            if (amp is not None and amp.enabled and amp_weight > 0.0
                    and "amp_window" in info):
                s = amp.score_window(info["amp_window"])
                # Center around 0.5 -> [-0.5, +0.5] * per-window scale so good
                # jazz phrasing beats mediocre phrasing densely across all 16 beats
                rew_buf[t, i] += (amp_weight * 0.12) * (s - 0.5)
                amp_scores.append(s)
                amp.add_fake_window(info["amp_window"])

            if dones[i] > 0.5:
                if info.get("truncated") and "final_obs" in info:
                    trunc_buf[t, i] = 1.0
                    boot_buf[t, i] = trainer.policy.value_one(
                        info["final_obs"], h[:, i:i + 1, :])
                h[:, i, :] = 0.0
                if "metrics" in info:
                    ep_metrics.append(info["metrics"])

    _, _, last_val, _ = trainer.policy.act_batch(obs, h, deterministic=True)
    return (obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf,
            last_val, boot_buf, trunc_buf, h_inits, ep_metrics, obs, h, amp_scores)


def make_policy_fn(trainer: RecurrentPPO, deterministic: bool = False):
    state = {"h": trainer.policy.init_hidden(1, trainer.device)}

    def fn(obs: np.ndarray) -> np.ndarray:
        a, _, _, h = trainer.policy.act(obs, state["h"],
                                        deterministic=deterministic)
        state["h"] = h
        return a

    return fn


def main():
    default_envs = max(1, min(6, (os.cpu_count() or 4) - 2))
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=6,
                    help="number of practice days to run")
    ap.add_argument("--steps-per-day", type=int, default=32768,
                    help="total 50 Hz control steps per practice day across all envs")
    ap.add_argument("--rollout-per-env", type=int, default=512,
                    help="steps per worker before each PPO update")
    ap.add_argument("--envs", type=int, default=default_envs,
                    help=f"parallel MuJoCo workers (default: {default_envs})")
    ap.add_argument("--mode", choices=["mixed", "curriculum", "transcribe", "discover"],
                    default="mixed",
                    help="mixed runs transcription + free-play workers together (no mode-switch shock)")
    ap.add_argument("--groove", choices=list(music.GROOVES), default="ii_v_i_c")
    ap.add_argument("--keys", type=int, nargs="+", default=[0, 5, 10, 7],
                    help="semitone transpositions to train across (default: 0 5 10 7 = C, F, Bb, G)")
    ap.add_argument("--transcription", type=str, default="evans_comp")
    ap.add_argument("--bc-prior", type=str, default=None,
                    help="BC pretrained checkpoint (.pt) used to warm-start and KL-anchor RL")
    ap.add_argument("--kl-coef", type=float, default=0.025,
                    help="KL penalty weight toward --bc-prior (0 disables)")
    ap.add_argument("--midi-dir", type=str, default="data/midis",
                    help="folder of real jazz .mid files for transcriptions + AMP discriminator")
    ap.add_argument("--amp-weight", type=float, default=20.0,
                    help="AMP jazz-style episode reward weight (0 disables)")
    ap.add_argument("--lr", type=float, default=1.5e-4,
                    help="PPO learning rate")
    ap.add_argument("--resume", type=str, default=None,
                    help="checkpoint .pt to resume from")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--stochastic-audition", action="store_true",
                    help="sample noisy actions during audition renders")
    ap.add_argument("--run-name", type=str, default=None,
                    help="folder name for this run (default: timestamp + git sha)")
    ap.add_argument("--out-dir", type=str, default="out/runs")
    ap.add_argument("--ckpt-dir", type=str, default="checkpoints")
    ap.add_argument("--journal", type=str, default="journal/maturation.jsonl")
    args = ap.parse_args()

    git_sha = _git_short_sha()
    midi_added = music.register_midi_transcriptions(args.midi_dir)
    real_corpus = [notes for _, notes in midi_io.load_midi_corpus(args.midi_dir)]
    amp = JazzAMP(real_corpus, device=args.device) if args.amp_weight > 0 else None
    if midi_added:
        print(f"Loaded {len(midi_added)} MIDI transcriptions + "
              f"{len(real_corpus)} real jazz phrases for AMP from '{args.midi_dir}'")

    audition_env = EmbodiedJazzEnv(
        hand="right", groove=args.groove,
        transcription=None, mode="discover",
        pyramidal=True, scorer=music.DiscoveryScorer(),
    )

    with VecEmbodiedEnv(
        n_envs=args.envs,
        midi_dir=args.midi_dir,
        keys=tuple(args.keys),
        hand="right", groove=args.groove,
        transcription=args.transcription, mode="transcribe",
        pyramidal=True,
    ) as envs:
        ppo_cfg = PPOConfig(
            lr=args.lr,
            kl_coef=args.kl_coef if args.bc_prior else 0.0,
        )
        ref_policy = None
        if args.bc_prior:
            bc_loaded = RecurrentPPO.load(args.bc_prior, device=args.device, load_opt=False)
            ref_policy = bc_loaded.policy

        if args.resume:
            trainer = RecurrentPPO.load(args.resume, device=args.device, cfg=ppo_cfg)
            prev_meta = getattr(trainer, "meta", {}) or {}
            start_day = int(prev_meta.get("day", 0)) + 1
            run_id = (args.run_name or prev_meta.get("run")
                      or os.path.basename(os.path.dirname(args.resume))
                      or f"{time.strftime('%Y-%m-%d_%H%M')}_{git_sha}")
            print(f"Resumed {args.resume} ({trainer.total_steps:,} steps) -> "
                  f"run '{run_id}' starting at Day {start_day} "
                  f"with {args.envs} parallel workers")
        elif args.bc_prior:
            trainer = RecurrentPPO.load(
                args.bc_prior, device=args.device, cfg=ppo_cfg, load_opt=False)
            trainer.total_steps = 0
            start_day = 1
            run_id = (args.run_name
                      or f"{time.strftime('%Y-%m-%d_%H%M')}_bc_{git_sha}")
            print(f"Warm-started from BC prior {args.bc_prior} (kl={ppo_cfg.kl_coef}) -> "
                  f"run '{run_id}' with {args.envs} parallel workers")
        else:
            policy = EmbodiedPolicy(envs.obs_dim, envs.act_dim, hidden=256)
            trainer = RecurrentPPO(policy, ppo_cfg, device=args.device)
            start_day = 1
            run_id = (args.run_name
                      or f"{time.strftime('%Y-%m-%d_%H%M')}_{git_sha}")
            print(f"Starting run '{run_id}' with {args.envs} parallel workers "
                  f"(obs={envs.obs_dim}, act={envs.act_dim})")

        if ref_policy is not None and ppo_cfg.kl_coef > 0.0:
            trainer.set_ref_policy(ref_policy)

        run_out_dir = os.path.join(args.out_dir, run_id)
        run_ckpt_dir = os.path.join(args.ckpt_dir, run_id)
        os.makedirs(run_out_dir, exist_ok=True)
        os.makedirs(run_ckpt_dir, exist_ok=True)
        _update_latest_symlink(args.out_dir, run_id)
        _update_latest_symlink(args.ckpt_dir, run_id)

        # Default curriculum for --mode curriculum
        schedule = [
            ("transcribe", "ii_v_i_c", "evans_comp"),
            ("transcribe", "ii_v_i_c", "guide_line"),
            ("discover",   "ii_v_i_c", None),
            ("discover",   "ii_v_i_c", None),
            ("discover",   "dorian_dm", None),
            ("discover",   "ii_v_i_c", None),
        ]
        trans_names = list(music.TRANSCRIPTIONS.keys())

        steps_per_update = args.rollout_per_env * args.envs

        for d_idx in range(args.days):
            day = start_day + d_idx
            if args.mode == "mixed":
                # Keep balanced transcribe/discover ratio for ANY --envs count
                n_trans = max(1, args.envs // 3) if args.envs >= 2 else 0
                worker_cfgs = []
                used_t = []
                for wi in range(args.envs):
                    if wi < n_trans:
                        tn = trans_names[(d_idx + wi) % len(trans_names)]
                        gr = music.TRANSCRIPTIONS[tn].groove
                        # Transpose native phrases across all active keys; keep raw MIDI
                        # phrases in their original key (0) so chord masks don't mismatch.
                        t_keys = tuple(args.keys) if tn in (
                            "evans_comp", "guide_line", "dorian_motif", "shell_stabs"
                        ) else (0,)
                        worker_cfgs.append(("transcribe", gr, tn, t_keys))
                        used_t.append(tn)
                    else:
                        gr = "dorian_dm" if (wi % 3 == 2) else "ii_v_i_c"
                        worker_cfgs.append(("discover", gr, None, tuple(args.keys)))
                envs.set_worker_modes(worker_cfgs)
                mode_ids = np.array(
                    [1 if c[0] == "transcribe" else 0 for c in worker_cfgs],
                    dtype=np.int64,
                )
                mode, groove, trans = "mixed", args.groove, "+".join(used_t[:2]) or None
            elif args.mode == "curriculum":
                mode, groove, trans = schedule[d_idx % len(schedule)]
                envs.set_mode(mode, groove=groove, transcription=trans)
                mode_ids = np.full(args.envs, 1 if mode == "transcribe" else 0, dtype=np.int64)
            else:
                mode = args.mode
                groove = args.groove
                trans = args.transcription if mode == "transcribe" else None
                envs.set_mode(mode, groove=groove, transcription=trans)
                mode_ids = np.full(args.envs, 1 if mode == "transcribe" else 0, dtype=np.int64)

            obs = envs.reset(base_seed=day * 1000)
            h = trainer.policy.init_hidden(args.envs, trainer.device)

            t0 = time.time()
            n_updates = max(1, args.steps_per_day // steps_per_update)
            stats = {}
            amp_stats = {}
            day_metrics = []
            day_amp_scores = []
            for _ in range(n_updates):
                out = collect_rollout_vec(
                    envs, trainer, args.rollout_per_env, obs, h,
                    amp=amp, amp_weight=args.amp_weight)
                stats = trainer.update(
                    *out[:7],
                    boot_vals=out[7], truncs=out[8], h_inits=out[9],
                    mode_ids=mode_ids,
                )
                day_metrics.extend(out[10])
                obs, h = out[11], out[12]
                day_amp_scores.extend(out[13])
                if amp is not None and amp.enabled:
                    amp_stats = amp.update(steps=1)

            elapsed = time.time() - t0
            sps = (n_updates * steps_per_update) / max(1e-3, elapsed)

            ckpt_path = os.path.join(run_ckpt_dir, f"day_{day:03d}.pt")
            trainer.save(ckpt_path, meta={
                "run": run_id, "commit": git_sha, "day": day,
                "mode": mode, "groove": groove, "transcription": trans,
            })

            # Always audition in FREE-PLAY discover mode: C major (key 0) +
            # a rotated non-C key (if training multi-key) + stochastic tripwire
            audition_env.set_mode("discover", groove=args.groove,
                                  transcription=None, keys=(0,))
            det_aud = not args.stochastic_audition
            if args.no_render:
                a_obs, _ = audition_env.reset(seed=100)
                pfn = make_policy_fn(trainer, deterministic=det_aud)
                done = False
                while not done:
                    a_obs, _, term, trunc, _ = audition_env.step(pfn(a_obs))
                    done = term or trunc
                aud = audition_env.metrics()
                mp4 = None
            else:
                mp4 = os.path.join(run_out_dir, f"day_{day:03d}.mp4")
                aud = render_audition(
                    audition_env, make_policy_fn(trainer, deterministic=det_aud),
                    mp4, seed=100,
                )

            # Transposed-key audition check (verifies true harmony reading, not C-only memory)
            alt_keys = [k for k in args.keys if k % 12 != 0]
            aud_alt = None
            if alt_keys:
                alt_k = alt_keys[d_idx % len(alt_keys)]
                audition_env.set_mode("discover", groove=args.groove,
                                      transcription=None, keys=(alt_k,))
                a_obs, _ = audition_env.reset(seed=102)
                alt_pfn = make_policy_fn(trainer, deterministic=True)
                done = False
                while not done:
                    a_obs, _, term, trunc, _ = audition_env.step(alt_pfn(a_obs))
                    done = term or trunc
                aud_alt = audition_env.metrics()

            # Fast stochastic audition tripwire (physics only, ~0.2s)
            audition_env.set_mode("discover", groove=args.groove,
                                  transcription=None, keys=(0,))
            a_obs, _ = audition_env.reset(seed=101)
            s_pfn = make_policy_fn(trainer, deterministic=False)
            done = False
            while not done:
                a_obs, _, term, trunc, _ = audition_env.step(s_pfn(a_obs))
                done = term or trunc
            aud_sto = audition_env.metrics()

            mean_rew = (float(np.mean([m.total_reward for m in day_metrics]))
                        if day_metrics else 0.0)
            mean_amp = (float(np.mean(day_amp_scores))
                        if day_amp_scores else 0.0)
            alt_str = (f" k{aud_alt.key_shift}={aud_alt.total_reward:+.1f}"
                       f"(oos={aud_alt.out_of_scale_frac:.0%})"
                       if aud_alt is not None else "")
            fstr = "/".join(str(int(round(x * 100))) for x in aud.finger_dist)
            print(
                f"Day {day:03d} [{mode:6s} {str(trans or groove)[:14]:14s}]  "
                f"steps={trainer.total_steps:,}  {sps:.0f} sps  "
                f"kl={stats.get('kl', 0):.2f}  lstd={stats.get('mean_logstd', 0):.2f}  "
                f"amp={mean_amp:.2f}  "
                f"aud: C={aud.total_reward:+.1f} sto={aud_sto.total_reward:+.1f}{alt_str} "
                f"on={aud.n_onsets} ch={aud.chords_played} "
                f"oos={aud.out_of_scale_frac:.0%} f={fstr}"
            )
            practice.journal(args.journal, {
                "run": run_id,
                "commit": git_sha,
                "day": day,
                "mode": mode,
                "groove": groove,
                "keys": list(args.keys),
                "transcription": trans,
                "total_steps": trainer.total_steps,
                "sps": round(sps, 1),
                "train_reward": round(mean_rew, 3),
                "ppo": stats,
                "amp": {"mean_score": round(mean_amp, 3), **amp_stats},
                "audition": dataclasses.asdict(aud),
                "audition_alt_key": dataclasses.asdict(aud_alt) if aud_alt else None,
                "audition_stochastic": dataclasses.asdict(aud_sto),
                "checkpoint": ckpt_path,
                "video": mp4,
            })


if __name__ == "__main__":
    main()
