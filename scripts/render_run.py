"""Render audition MP4s from saved checkpoints (e.g. after an overnight --no-render run).

Examples:
    # Render specific peak days from the latest run
    python scripts/render_run.py --days 51 61 131 141 151

    # Render every 10th day of the latest run
    python scripts/render_run.py --every 10

    # Render a specific checkpoint in transcribe mode to see how well it learned Evans comping!
    python scripts/render_run.py --days 141 --mode transcribe --transcription evans_comp
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jazzhand import music
from jazzhand.agent import RecurrentPPO
from jazzhand.embodied_env import EmbodiedJazzEnv, render_audition


def make_policy_fn(trainer: RecurrentPPO, deterministic: bool = True):
    state = {"h": trainer.policy.init_hidden(1, trainer.device)}

    def fn(obs):
        a, _, _, h = trainer.policy.act(obs, state["h"],
                                        deterministic=deterministic)
        state["h"] = h
        return a

    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, default="latest",
                    help="run folder under checkpoints/ (default: latest)")
    ap.add_argument("--days", type=int, nargs="*", default=None,
                    help="specific day numbers to render (e.g. --days 51 61 141)")
    ap.add_argument("--every", type=int, default=None,
                    help="render every Nth day if --days is not given")
    ap.add_argument("--mode", choices=["discover", "transcribe"], default="discover")
    ap.add_argument("--groove", choices=list(music.GROOVES), default="ii_v_i_c")
    ap.add_argument("--key", type=int, default=0,
                    help="semitone transposition (0=C, 5=F, 10=Bb, 7=G)")
    ap.add_argument("--transcription", choices=list(music.TRANSCRIPTIONS),
                    default="evans_comp")
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()

    ckpt_dir = os.path.join("checkpoints", args.run)
    run_name = os.path.basename(os.path.realpath(ckpt_dir))
    out_dir = os.path.join("out", "runs", run_name)
    os.makedirs(out_dir, exist_ok=True)

    if args.days:
        ckpts = [os.path.join(ckpt_dir, f"day_{d:03d}.pt") for d in args.days]
    else:
        all_ckpts = sorted(glob.glob(os.path.join(ckpt_dir, "day_*.pt")))
        step = args.every or 10
        ckpts = all_ckpts[::step]
        if all_ckpts and all_ckpts[-1] not in ckpts:
            ckpts.append(all_ckpts[-1])

    env = EmbodiedJazzEnv(
        hand="right",
        groove=args.groove,
        transcription=args.transcription if args.mode == "transcribe" else None,
        mode=args.mode,
        keys=(args.key,),
        pyramidal=True,
        scorer=music.DiscoveryScorer(),
    )

    k_sfx = "" if args.key % 12 == 0 else f"_k{args.key % 12}"
    suffix = ("" if args.mode == "discover" else f"_{args.transcription}") + k_sfx
    for path in ckpts:
        if not os.path.exists(path):
            print(f"Skipping missing {path}")
            continue
        base = os.path.splitext(os.path.basename(path))[0]
        mp4 = os.path.join(out_dir, f"{base}{suffix}.mp4")
        trainer = RecurrentPPO.load(path, device="cpu")
        aud = render_audition(
            env,
            make_policy_fn(trainer, deterministic=not args.stochastic),
            mp4,
            seed=args.seed,
        )
        fstr = "/".join(str(int(round(x * 100))) for x in aud.finger_dist)
        print(f"Rendered {mp4}  "
              f"onsets={aud.n_onsets} chords={aud.chords_played} "
              f"pitches={aud.unique_pitches} oos={aud.out_of_scale_frac:.0%} "
              f"f={fstr} rew={aud.total_reward:+.1f}")


if __name__ == "__main__":
    main()
