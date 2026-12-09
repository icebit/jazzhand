"""Build a large 5-finger physical embodied jazz dataset from PiJAMA / MIDI corpora.

For each real jazz piano MIDI file:
  1. Infers real per-2-beat harmony (chord_mask, scale_mask) directly from the
     full recording (LH + RH) — genuine jazz changes across all 12 keys.
  2. Extracts clean 16-beat right-hand phrases sized to the Shadow Hand's ~7th span.
  3. Solves ergonomic 5-finger fingerings (thumb-under, quiet arm, common-tone
     pivots) via Viterbi DP (`jazzhand.fingering`).
  4. Executes each phrase inside MuJoCo (`EmbodiedJazzEnv(egocentric_obs=True)`)
     using cached IK across parallel CPU workers, keeping clean trajectories
     and saving compressed `.npz` shards to `data/embodied_shards/`.

Usage:
    # Quick starter build (200 real PiJAMA phrases, ~2-3 min on 6 cores)
    python3 scripts/build_embodied_dataset.py --max-episodes 200 --workers 6

    # Big overnight build (2,500 real PiJAMA phrases -> ~1.25M clean 5-finger frames!)
    caffeinate -is python3 scripts/build_embodied_dataset.py --max-episodes 2500 --workers 6
"""
from __future__ import annotations

import argparse
import glob
import multiprocessing as mp
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jazzhand import fingering, ik, midi_io, music
from jazzhand.embodied_env import EmbodiedJazzEnv

PRESS_T = 0.065
RELEASE_T = 0.045
TRAVEL_LIFT = 0.018


def _smooth(a, b, s):
    s = float(np.clip(s, 0.0, 1.0))
    s = s * s * (3.0 - 2.0 * s)
    return a + (b - a) * s


# Real jazz chord templates: (quality_name, chord_intervals, scale_intervals)
_CHORD_TEMPLATES = [
    ("maj7", (0, 4, 7, 11), (0, 2, 4, 5, 7, 9, 11)),
    ("m7",   (0, 3, 7, 10), (0, 2, 3, 5, 7, 9, 10)),
    ("dom7", (0, 4, 7, 10), (0, 2, 4, 5, 7, 9, 10)),
    ("m7b5", (0, 3, 6, 10), (0, 2, 3, 5, 6, 8, 10)),
    ("dim7", (0, 3, 6, 9),  (0, 2, 3, 5, 6, 8, 9, 11)),
]


def _infer_groove(all_notes: list[tuple[float, float, int, float]],
                  b0: float, length_beats: float = 16.0,
                  bpm: float = 100.0) -> music.Groove:
    """Snap each 2-beat PiJAMA window to the best real jazz chord template."""
    chords = []
    for seg in range(int(length_beats // 2)):
        s0 = b0 + seg * 2.0
        s1 = s0 + 2.0
        win = [n for n in all_notes if s0 - 0.1 <= n[0] < s1]
        if not win:
            prev = chords[-1] if chords else music.ChordSpan(
                "Cmaj7", 2.0, 0, (0, 4, 7, 11), (0, 2, 4, 5, 7, 9, 11), (36, 43))
            chords.append(prev)
            continue
        pc_w = np.zeros(12, dtype=np.float64)
        low_notes = []
        for _b, dur, m, _v in win:
            pc_w[m % 12] += 1.0 + min(dur, 2.0) + (1.2 if m < 60 else 0.0)
            if m < 60:
                low_notes.append(m)
        bass_pc = (min(low_notes) % 12) if low_notes else -1

        best_sc = -1e9
        best_span = None
        for root in range(12):
            for qname, c_iv, s_iv in _CHORD_TEMPLATES:
                c_pcs = tuple((root + x) % 12 for x in c_iv)
                s_pcs = tuple((root + x) % 12 for x in s_iv)
                sc = (1.6 * sum(pc_w[p] for p in c_pcs)
                      + 0.6 * sum(pc_w[p] for p in s_pcs if p not in c_pcs)
                      - 1.4 * sum(pc_w[p] for p in range(12) if p not in s_pcs))
                if root == bass_pc:
                    sc += 2.0
                if sc > best_sc:
                    best_sc = sc
                    bass_m = min(low_notes) if low_notes else (36 + root)
                    best_span = music.ChordSpan(
                        f"{qname}_{root}", 2.0, root, c_pcs, s_pcs, (bass_m, bass_m))
        chords.append(best_span)
    return music.Groove("pijama_real", bpm, chords)


def _group_hits(notes: list[tuple[float, float, int, float]]
                ) -> list[tuple[float, float, list[int]]]:
    buckets: dict[int, list[tuple[float, float, int, float]]] = defaultdict(list)
    for b, d, m, v in notes:
        buckets[round(b * 16)].append((b, d, m, v))
    hits = []
    for k in sorted(buckets):
        evs = buckets[k]
        beat = evs[0][0]
        dur = max(0.12, min(max(e[1] for e in evs), 2.0))
        midis = sorted({e[2] for e in evs})
        if 1 <= len(midis) <= 4 and (midis[-1] - midis[0]) <= 11:
            hits.append((beat, dur, midis))
    return hits


def _desired_pose(t: float, hits, plans, spb: float, u_neutral: np.ndarray, iz: int):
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


def _worker_build(args_tuple):
    worker_id, midi_paths, target_count, seed = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    env = EmbodiedJazzEnv(hand="right", pyramidal=True, egocentric_obs=True,
                          episode_beats=16.0, seed=seed)
    kin = ik.HandKinematics(env.scene, env.hand)
    layout_map = {k.midi: k for k in env.scene.layout}
    iz = env.act_names.index(f"{env.hand}_A_slide_z")
    plan_cache: dict[tuple, ik.ChordPlan] = {}
    rng = np.random.default_rng(seed)

    episodes = []
    attempted = 0
    for path in midi_paths:
        if len(episodes) >= target_count:
            break
        try:
            raw = midi_io.parse_midi(path)
        except Exception:
            continue
        if len(raw) < 40:
            continue
        max_b = max(n[0] for n in raw)
        # Sample up to 6 well-spaced 16-beat windows per MIDI track
        if max_b < 20.0:
            continue
        starts = rng.uniform(4.0, max(4.1, max_b - 18.0), size=6)
        for b0 in starts:
            if len(episodes) >= target_count:
                break
            win_all = [(b - b0, d, m, v) for b, d, m, v in raw if b0 <= b < b0 + 16.0]
            rh = midi_io._fit_rh_window(win_all, lo=env.lo, hi=env.hi, max_span=11)
            hits = _group_hits(rh)
            if not (10 <= len(hits) <= 44):
                continue

            groove = _infer_groove(raw, b0, length_beats=16.0, bpm=96.0)
            # Filter out noisy/atonal slices so training harmony alignment is razor-clean
            in_sc = sum(1 for b, _, m, _ in rh
                        if (m % 12) in groove.chord_at(b)[0].scale_pcs)
            if in_sc / max(1, len(rh)) < 0.72:
                continue

            attempted += 1
            fings = fingering.solve_phrase_fingering([h[2] for h in hits])
            plans = []
            prev_u = None
            for (_, _, midis), fing in zip(hits, fings):
                key = (tuple(midis), tuple(fing))
                if key not in plan_cache:
                    targets = {f: ik.key_target(layout_map[n], ik.PAD_OFFSET)
                               for n, f in zip(midis, fing)}
                    u_touch, res = kin.solve(targets, u0=prev_u)
                    plan_cache[key] = ik.plan_chord(
                        kin, midis, prev_u, choice=(0.0, fing, u_touch, res))
                p = plan_cache[key]
                plans.append(p)
                prev_u = p.u_press

            trans = music.Transcription(
                name="pijama", groove="pijama_real", length_beats=16.0,
                notes=[music.NoteEvent(b, d, m, v) for b, d, m, v in rh],
            )
            env.base_groove = groove
            env.base_transcription = trans
            env.mode = "transcribe"
            env.keys = (0,)
            obs, _ = env.reset(seed=int(rng.integers(0, 1_000_000)))
            spb = 60.0 / groove.bpm

            ep_obs, ep_act = [], []
            done = False
            while not done:
                u_des = _desired_pose(env.t, hits, plans, spb, env.u_neutral, iz)
                u_des = np.clip(u_des, env.lo_ctrl, env.hi_ctrl)
                u_target = env.u_cur + (u_des - env.u_cur) / env.ctrl_alpha
                a_hand = env.target_to_action(u_target)
                a_exp = np.concatenate([a_hand, [-0.6]]).astype(np.float32)
                ep_obs.append(obs.astype(np.float32))
                ep_act.append(a_exp)
                obs, _, term, trunc, info = env.step(a_exp)
                done = term or trunc

            # Keep trajectories that actually produced clean notes in physics
            played = info["metrics"].n_onsets
            target_n = sum(len(h[2]) for h in hits)
            if played >= max(8, int(0.45 * target_n)):
                episodes.append((
                    np.stack(ep_obs, axis=0),
                    np.stack(ep_act, axis=0),
                    np.array(info["metrics"].finger_dist, dtype=np.float32),
                ))

    return worker_id, episodes, attempted


def main():
    default_w = max(1, min(6, (os.cpu_count() or 4) - 2))
    ap = argparse.ArgumentParser()
    ap.add_argument("--midi-dirs", nargs="+", default=["data/pijama", "data/midis"])
    ap.add_argument("--out-dir", type=str, default="data/embodied_shards")
    ap.add_argument("--max-episodes", type=int, default=200)
    ap.add_argument("--shard-size", type=int, default=100)
    ap.add_argument("--workers", type=int, default=default_w)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    all_mids = []
    for d in args.midi_dirs:
        if os.path.isdir(d):
            for root, _, files in os.walk(d):
                for fn in files:
                    if fn.lower().endswith((".mid", ".midi")):
                        all_mids.append(os.path.join(root, fn))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(all_mids)
    print(f"Found {len(all_mids)} MIDI files. Building up to {args.max_episodes} "
          f"5-finger embodied episodes across {args.workers} workers...")

    t0 = time.time()
    chunks = [all_mids[i::args.workers] for i in range(args.workers)]
    per_w = max(1, (args.max_episodes + args.workers - 1) // args.workers)
    jobs = [(i, chunks[i], per_w, args.seed + i * 997) for i in range(args.workers)]

    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        results = pool.map(_worker_build, jobs)

    all_eps = []
    total_att = 0
    for wid, eps, att in results:
        all_eps.extend(eps)
        total_att += att
    all_eps = all_eps[:args.max_episodes]

    os.makedirs(args.out_dir, exist_ok=True)
    n_shards = 0
    for s in range(0, len(all_eps), args.shard_size):
        batch = all_eps[s:s + args.shard_size]
        # Pad/trim all episodes to common length (500 steps = 16 beats at 96 BPM)
        T = min(ep[0].shape[0] for ep in batch)
        obs_arr = np.stack([ep[0][:T] for ep in batch], axis=0).astype(np.float16)
        act_arr = np.stack([ep[1][:T] for ep in batch], axis=0).astype(np.float32)
        path = os.path.join(args.out_dir, f"shard_{n_shards:03d}.npz")
        np.savez_compressed(path, obs=obs_arr, act=act_arr)
        n_shards += 1

    f_mean = (np.mean([ep[2] for ep in all_eps], axis=0)
              if all_eps else np.zeros(5))
    fstr = "/".join(str(int(round(x * 100))) for x in f_mean)
    print(f"Built {len(all_eps)} clean 5-finger episodes (from {total_att} attempted) "
          f"in {time.time() - t0:.1f}s -> {n_shards} shard(s) in {args.out_dir}")
    print(f"Dataset average finger usage [th/ff/mf/rf/lf]: {fstr}")


if __name__ == "__main__":
    main()
