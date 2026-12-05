"""Probe-table unit test for DiscoveryScorer (from docs/stuck_modes_audit.md).

Enforces the musical ordering:
    scale/arpeggio & musical comp+line > ping-pong > random chromatic > wrong notes < 0
    and silence < 0.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jazzhand import music


def run_strategy(fn, n_episodes: int = 30) -> tuple[float, float]:
    g = music.GROOVES["ii_v_i_c"]
    sc = music.DiscoveryScorer()
    rng = np.random.default_rng(0)
    spb = 60.0 / g.bpm
    dt_beats = 0.02 / spb
    ep1, last = 0.0, 0.0
    for ep in range(n_episodes):
        sc.reset_episode()
        events = fn(rng, g)  # dict[step_idx -> list[(midi, vel)]]
        tot = 0.0
        for step in range(500):
            beat = step * dt_beats
            ons = events.get(step, [])
            n_down = len(ons)
            tot += sc.step(ons, n_down, 0.05, g, beat, dt_beats, has_contact=bool(ons))
        if ep == 0:
            ep1 = tot
        last = tot
    return ep1, last


def _beat_to_step(beat: float, bpm: float = 96.0) -> int:
    return int(round(beat / (0.02 / (60.0 / bpm))))


def strat_musical_mix(rng, g):
    """Real ii-V-I comping + stepwise melody over 16 beats."""
    seq = [
        (0.0, [65, 69, 72]), (0.64, [74]), (1.0, [72]), (1.64, [69]),
        (2.64, [65, 72]), (3.64, [71]),
        (4.0, [65, 67, 71]), (4.64, [69]), (5.0, [67]), (5.64, [65]),
        (6.64, [67, 71]), (7.64, [64]),
        (8.0, [64, 67, 71]), (8.64, [74]), (9.0, [72]), (9.64, [71]),
        (10.64, [67, 71]), (11.64, [69]),
        (12.0, [61, 64, 67]), (12.64, [69]), (13.0, [67]), (13.64, [64]),
        (14.64, [67, 70]), (15.64, [69]),
    ]
    return {_beat_to_step(b): [(m, 0.58) for m in ms] for b, ms in seq}


def strat_scale_run(rng, g):
    c_maj = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 74, 72, 71, 69, 67, 65]
    out = {}
    for i in range(32):
        b = i * 0.5
        out[_beat_to_step(b)] = [(c_maj[i % len(c_maj)], 0.58)]
    return out


def strat_chord_plus_random(rng, g):
    out = {}
    voicings = [[65, 69, 72], [65, 67, 71], [64, 67, 71], [61, 64, 67]]
    for beat in range(16):
        v = voicings[beat // 4]
        out[_beat_to_step(float(beat))] = [(m, 0.58) for m in v]
        out[_beat_to_step(beat + 0.5)] = [(int(rng.integers(58, 78)), 0.58)]
    return out


def strat_random_chromatic_singles(rng, g):
    out = {}
    for i in range(32):
        out[_beat_to_step(i * 0.5)] = [(int(rng.integers(58, 78)), 0.58)]
    return out


def strat_random_chromatic_dyads(rng, g):
    out = {}
    for i in range(32):
        m1 = int(rng.integers(58, 75))
        m2 = m1 + int(rng.integers(2, 7))
        out[_beat_to_step(i * 0.5)] = [(m1, 0.58), (m2, 0.58)]
    return out


def strat_ping_pong(rng, g):
    out = {}
    for beat in range(16):
        v = [60, 64, 67] if beat % 2 == 0 else [62, 65, 69]
        out[_beat_to_step(float(beat))] = [(m, 0.58) for m in v]
    return out


def strat_wrong_notes(rng, g):
    bad = [66, 70, 61]  # F#, Bb, C#
    out = {}
    for i in range(32):
        out[_beat_to_step(i * 0.5)] = [(bad[i % 3], 0.58)]
    return out


def strat_silence(rng, g):
    return {}


def main():
    strategies = [
        ("musical comp+line",      strat_musical_mix),
        ("C-major scale run",      strat_scale_run),
        ("chord + random offbeat", strat_chord_plus_random),
        ("ping-pong 2 voicings",   strat_ping_pong),
        ("random chrom singles",   strat_random_chromatic_singles),
        ("random chrom dyads",     strat_random_chromatic_dyads),
        ("wrong notes only",       strat_wrong_notes),
        ("silence",                strat_silence),
    ]
    res = {}
    print(f"{'strategy':26s} | {'ep 1':>7s} | {'ep 30':>7s}")
    print("-" * 46)
    for name, fn in strategies:
        e1, e30 = run_strategy(fn)
        res[name] = (e1, e30)
        print(f"{name:26s} | {e1:+7.2f} | {e30:+7.2f}")

    # Hard ordering assertions (both ep1 and steady-state ep30)
    assert res["musical comp+line"][1] > res["chord + random offbeat"][1], "musical mix must beat chord+random"
    assert res["C-major scale run"][1] > res["random chrom singles"][1], "scale must beat random singles"
    assert res["C-major scale run"][1] > res["random chrom dyads"][1], "scale must beat random dyads"
    assert res["musical comp+line"][1] > res["ping-pong 2 voicings"][1], "musical mix must beat ping-pong"
    assert res["wrong notes only"][0] < 0.0 and res["wrong notes only"][1] < 0.0, "wrong notes must be < 0"
    assert res["silence"][0] < 0.0 and res["silence"][1] < 0.0, "silence must be < 0"

    # Technique probe: 5-finger quiet-arm scale must beat 1-finger pinky-drag scale
    g = music.GROOVES["ii_v_i_c"]
    dt_b = 0.02 / (60.0 / g.bpm)
    scale_notes = [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60, 62]
    sc_5f = music.DiscoveryScorer(); sc_5f.reset_episode()
    sc_1f = music.DiscoveryScorer(); sc_1f.reset_episode()
    r_5f = r_1f = 0.0
    ev_map = {_beat_to_step(i * 0.5): (scale_notes[i % len(scale_notes)], i % 5) for i in range(32)}
    for step in range(500):
        b = step * dt_b
        if step in ev_map:
            m, f5 = ev_map[step]
            r_5f += sc_5f.step([(m, 0.58)], 1, 0.05, g, b, dt_b, True, arm_speed=0.02, active_fingers=(f5,))
            r_1f += sc_1f.step([(m, 0.58)], 1, 0.05, g, b, dt_b, True, arm_speed=0.35, active_fingers=(4,))
        else:
            r_5f += sc_5f.step([], 0, 0.03, g, b, dt_b, True, arm_speed=0.01)
            r_1f += sc_1f.step([], 0, 0.03, g, b, dt_b, True, arm_speed=0.30)
    print(f"\n5-finger quiet arm: {r_5f:+.2f} vs 1-finger pinky-drag: {r_1f:+.2f}")
    assert r_5f > r_1f + 5.0, "5-finger quiet arm must decisively beat pinky-drag"
    print("ALL SCORER PROBE ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
