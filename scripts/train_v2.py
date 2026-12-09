"""Train Jazzhand v2: Embodied Action-Chunking Flow-Matching Transformer.

Learns 5-finger piano biomechanics + multi-bar jazz phrasing directly from real
PiJAMA embodied trajectories (`data/embodied_shards/`), with 50% reference
dropout so one unified network handles both transcription and free improvisation.

Supports Apple Silicon MPS (`--device mps`), NVIDIA CUDA (`--device cuda`),
or CPU (`--device cpu`), with `--device auto` selecting the fastest available.

Usage:
    # 1. Build embodied shards from PiJAMA first
    python3 scripts/build_embodied_dataset.py --max-episodes 400 --workers 6

    # 2. Train the 12M-param Embodied Flow-Matching Transformer on Mac GPU (MPS)
    python3 scripts/train_v2.py --epochs 120 --batch-size 32 --eval-every 20
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jazzhand import music
from jazzhand.embodied_env import EmbodiedJazzEnv, render_audition
from jazzhand.transformer_policy import CHUNK_SIZE, EmbodiedJazzTransformer


def _pick_device(req: str) -> str:
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_shards(shard_dir: str) -> tuple[np.ndarray, np.ndarray]:
    paths = sorted(glob.glob(os.path.join(shard_dir, "shard_*.npz")))
    if not paths:
        raise FileNotFoundError(
            f"No shards found in {shard_dir}. Run scripts/build_embodied_dataset.py first."
        )
    obs_list, act_list = [], []
    min_t = None
    for p in paths:
        d = np.load(p)
        o, a = d["obs"].astype(np.float32), d["act"].astype(np.float32)
        min_t = o.shape[1] if min_t is None else min(min_t, o.shape[1])
        obs_list.append(o)
        act_list.append(a)
    obs = np.concatenate([o[:, :min_t] for o in obs_list], axis=0)
    act = np.concatenate([a[:, :min_t] for a in act_list], axis=0)
    return obs, act


def make_chunk_policy_fn(model: EmbodiedJazzTransformer, device: str,
                         temp: float = 0.65, steps: int = 8,
                         harmony_idx: np.ndarray | None = None,
                         cfg_scale: float = 2.5):
    """Wraps EmbodiedJazzTransformer with optional Harmony CFG for auditions."""
    C = model.chunk_size
    state = {"obs_hist": [], "buf": None, "ptr": C}

    def fn(obs: np.ndarray) -> np.ndarray:
        if state["ptr"] >= C:
            state["obs_hist"].append(obs.astype(np.float32))
            seq = np.stack(state["obs_hist"][-model.max_tokens:], axis=0)
            x_c = torch.as_tensor(seq[None], dtype=torch.float32, device=device)
            x_u = None
            if harmony_idx is not None and cfg_scale > 1.0:
                seq_u = seq.copy()
                seq_u[:, harmony_idx] = 0.0
                x_u = torch.as_tensor(seq_u[None], dtype=torch.float32, device=device)
            state["buf"] = model.sample_chunk(
                x_c, steps=steps, temp=temp,
                uncond_history=x_u, cfg_scale=cfg_scale,
            )
            state["ptr"] = 0
        a = state["buf"][state["ptr"]]
        state["ptr"] += 1
        return a

    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir", type=str, default="data/embodied_shards")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--ref-dropout", type=float, default=0.50,
                    help="fraction of training episodes with reference channel masked to 0")
    ap.add_argument("--harmony-dropout", type=float, default=0.15,
                    help="fraction of training episodes with harmony masked for CFG")
    ap.add_argument("--cfg-scale", type=float, default=2.5,
                    help="Harmony Classifier-Free Guidance scale during free-play auditions")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--temp", type=float, default=0.65,
                    help="Flow-Matching sampling temperature during free-play auditions")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    device = _pick_device(args.device)
    obs_all, act_all = load_shards(args.shard_dir)
    N, T, obs_dim = obs_all.shape
    act_dim = act_all.shape[-1]
    S = T // CHUNK_SIZE
    T_use = S * CHUNK_SIZE

    # Chunk start observations: (N, S, obs_dim); target action chunks: (N, S, C, act_dim)
    obs_tok = obs_all[:, :T_use:CHUNK_SIZE, :]
    act_chk = act_all[:, :T_use, :].reshape(N, S, CHUNK_SIZE, act_dim)

    model = EmbodiedJazzTransformer(
        obs_dim=obs_dim, act_dim=act_dim,
        chunk_size=CHUNK_SIZE, d_model=args.d_model,
        n_layers=args.n_layers, max_tokens=max(64, S + 4),
    ).to(device)
    model.set_obs_stats(obs_tok.mean(axis=(0, 1)), obs_tok.std(axis=(0, 1)))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {N} embodied episodes ({N * T:,} frames, {S} chunks/ep) | "
          f"EmbodiedJazzTransformer: {n_params / 1e6:.2f}M params on {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    run_id = args.run_name or f"v2_{time.strftime('%Y-%m-%d_%H%M')}"
    out_dir = os.path.join("out", "runs", run_id)
    ckpt_dir = os.path.join("checkpoints", run_id)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    aud_env = EmbodiedJazzEnv(
        hand="right", groove="ii_v_i_c", transcription=None,
        mode="discover", keys=(0,), pyramidal=True, egocentric_obs=True,
    )
    ref_dim = 1 + 2 * aud_env.n_keys   # [has_ref, active, upcoming] at tail of obs
    harmony_idx = aud_env.harmony_mask_indices()
    rng = np.random.default_rng(0)

    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = rng.permutation(N)
        losses = []
        for s in range(0, N, args.batch_size):
            idx = perm[s:s + args.batch_size]
            ob = obs_tok[idx].copy()
            ac = act_chk[idx]
            # Reference dropout: 50% of batch masks out ref channel -> free improvisation
            drop_ref = rng.random(len(idx)) < args.ref_dropout
            if np.any(drop_ref):
                ob[drop_ref, :, -ref_dim:] = 0.0
            # Harmony dropout (only when ref is also dropped) -> enables Harmony CFG!
            drop_harm = drop_ref & (rng.random(len(idx)) < args.harmony_dropout)
            if np.any(drop_harm):
                ob[np.ix_(drop_harm, np.arange(S), harmony_idx)] = 0.0

            ob_t = torch.as_tensor(ob, dtype=torch.float32, device=device)
            ac_t = torch.as_tensor(ac, dtype=torch.float32, device=device)
            loss = model.flow_loss(ob_t, ac_t)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(f"Epoch {ep:3d}/{args.epochs}  flow_mse={np.mean(losses):.4f}  "
                  f"lr={sched.get_last_lr()[0]:.2e}  ({time.time() - t0:.1f}s)")

        if ep % args.eval_every == 0 or ep == args.epochs:
            ckpt = os.path.join(ckpt_dir, f"epoch_{ep:03d}.pt")
            model.save(ckpt, meta={
                "epoch": ep, "flow_mse": float(np.mean(losses)),
                "harmony_idx": harmony_idx.tolist(),
            })

            aud_env.set_mode("discover", groove="ii_v_i_c", transcription=None, keys=(0,))
            pfn = make_chunk_policy_fn(
                model, device=device, temp=args.temp,
                harmony_idx=harmony_idx, cfg_scale=args.cfg_scale,
            )
            if args.no_render:
                o, _ = aud_env.reset(seed=100)
                done = False
                while not done:
                    o, _, term, trunc, _ = aud_env.step(pfn(o))
                    done = term or trunc
                aud = aud_env.metrics()
            else:
                mp4 = os.path.join(out_dir, f"epoch_{ep:03d}_free_C.mp4")
                aud = render_audition(aud_env, pfn, mp4, seed=100)
            fstr = "/".join(str(int(round(x * 100))) for x in aud.finger_dist)
            print(f"  [Audition C free-play] onsets={aud.n_onsets} chords={aud.chords_played} "
                  f"pitches={aud.unique_pitches} oos={aud.out_of_scale_frac:.0%} "
                  f"f={fstr} rew={aud.total_reward:+.1f}")


if __name__ == "__main__":
    main()
