"""Practice mode: learn a voicing by listening to what the physics plays.

The IK planner is the teacher showing a hand shape. Practice then does what a
pianist does with a new voicing: play it, listen to which keys actually
sounded (and which shouldn't have), adjust, repeat. "Adjust" is CMA-ES over a
correction to the press pose; "listen" is the KeyReader.

The outcome is a `Voicing`: data for the vocabulary library (notes, fingering,
poses, mastery, practice history), not hidden in network weights.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from . import ik, piano
from .scene import FINGER_NUMBER, Scene

SETTLE_T = 0.04        # s near hover before the press: the hand is still arriving
PRESS_T = 0.07         # s from hover to press (matches the player)
ON_TIME = 0.10         # a note must sound within this long after the press lands
HOLD_T = 0.30          # s held down
RELEASE_T = 0.05       # s from press back to hover (matches the player)
AFTER_T = 0.10         # s listened to after the release: no stray notes on the lift
LISTEN_T = 0.10        # notes must be sounding during the last LISTEN_T of the hold
ARRIVAL_SLOP = 0.75    # std of the arrival error, in SCALE units
N_ARRIVALS = 2         # arrivals averaged per candidate while practising
MAX_FINGERINGS = 3     # alternative fingerings tried on a voicing that won't come clean

# correction scale per actuator kind, in one CMA-ES unit
SCALE = {"slide": 0.004, "WRJ": 0.05, "finger": 0.08}


@dataclass
class TrialResult:
    reward: float
    correct: list[int]          # target notes sounding at the end of the hold
    wrong: list[int]            # other notes that sounded at any point
    target_depth: list[float]   # deepest travel of each target key, 0..1
    effort: float               # mean |actuator force| / force limit, fingers


@dataclass
class Voicing:
    """A practised voicing: one entry of the vocabulary library."""
    hand: str
    notes: list[int]
    fingering: list[str]
    u_hover: list[float]
    u_press: list[float]
    mastery: float = 0.0            # clean-play rate under perturbation, 0..1
    score: float = 0.0              # best practice reward reached
    trials: int = 0
    history: list = field(default_factory=list)   # (trial, reward, n_correct, n_wrong)

    @property
    def key(self) -> str:
        return voicing_key(self.hand, self.notes)

    @property
    def name(self) -> str:
        return " ".join(piano.note_name(n) for n in self.notes)


def voicing_key(hand: str, notes) -> str:
    return f"{hand}_" + "-".join(piano.note_name(n) for n in sorted(notes))


class Practice:
    """Plays one hand's voicing in physics and scores what it hears."""

    def __init__(self, scene: Scene, hand: str):
        self.scene, self.hand = scene, hand
        self.m = scene.model
        self.d = mujoco.MjData(self.m)
        self.kin = ik.HandKinematics(scene, hand)
        self.reader = piano.KeyReader(self.m, scene.layout)
        self.acts = self.kin.acts
        names = self.kin.names
        self.scale = np.array([SCALE["slide"] if "slide" in n else
                               SCALE["WRJ"] if "WRJ" in n else SCALE["finger"]
                               for n in names])
        self.finger_acts = np.array(["slide" not in n and "WRJ" not in n
                                     for n in names])
        self.frange = np.abs(self.m.actuator_forcerange[self.acts, 1])

    # -- one attempt ---------------------------------------------------------
    def trial(self, notes, u_hover, u_press, start_noise=None) -> TrialResult:
        m, d, kin = self.m, self.d, self.kin
        mujoco.mj_resetData(m, d)
        u0 = u_hover if start_noise is None else np.clip(
            u_hover + start_noise, kin.lo, kin.hi)
        for ui, entries in zip(u0, kin.qmap):
            for adr, c in entries:
                d.qpos[adr] = ui * c
        d.ctrl[self.acts] = u0
        mujoco.mj_forward(m, d)

        dt = m.opt.timestep
        n_settle, n_press = int(SETTLE_T / dt), int(PRESS_T / dt)
        n_hold, n_listen = int(HOLD_T / dt), int(LISTEN_T / dt)
        targets = np.isin(self.reader.midis, notes)
        max_depth = np.zeros(len(self.reader.midis))
        heard = np.zeros(len(self.reader.midis), dtype=bool)
        on_time = np.zeros(len(self.reader.midis), dtype=bool)
        n_on_time = n_settle + n_press + int(ON_TIME / dt)
        n_play = n_settle + n_press + n_hold
        n_release, n_after = int(RELEASE_T / dt), int(AFTER_T / dt)
        effort = []
        for i in range(n_play + n_release + n_after):
            if i >= n_play:                                   # lift off
                s = min(1.0, (i - n_play) / n_release)
                s = s * s * (3 - 2 * s)
                d.ctrl[self.acts] = u_press + (u_hover - u_press) * s
            elif i >= n_settle:
                s = min(1.0, (i - n_settle) / n_press)
                s = s * s * (3 - 2 * s)
                d.ctrl[self.acts] = u0 + (u_press - u0) * s
            mujoco.mj_step(m, d)
            depth = self.reader.depth(d)
            np.maximum(max_depth, depth, out=max_depth)
            if i < n_on_time:
                on_time |= depth > piano.PRESS_FRACTION
            if n_play - n_listen <= i < n_play:
                heard |= self.reader.down(d)
                f = np.abs(d.actuator_force[self.acts]) / self.frange
                effort.append(f[self.finger_acts].mean())
        down_ever = max_depth > piano.PRESS_FRACTION
        correct = self.reader.midis[targets & heard & on_time]
        wrong = self.reader.midis[~targets & down_ever]
        t_depth = max_depth[targets]
        eff = float(np.mean(effort))
        # what a pianist cares about, in order: the right notes sound, no
        # others do, and it doesn't take a death grip. The depth terms are
        # "almost": partial credit / blame so the search has a gradient to follow.
        near_miss = np.clip(max_depth[~targets] / piano.PRESS_FRACTION, 0, 1)
        reward = (len(correct) - 2.0 * len(wrong)
                  + 0.5 * np.mean(np.clip(t_depth / 0.8, 0, 1))
                  - 0.5 * np.sort(near_miss)[-3:].sum()
                  - 0.5 * eff)
        return TrialResult(float(reward), correct.tolist(), wrong.tolist(),
                           t_depth.round(3).tolist(), eff)

    def clean(self, r: TrialResult, notes) -> bool:
        return len(r.correct) == len(notes) and not r.wrong

    # -- practice session ----------------------------------------------------
    def learn(self, notes, voicing: Voicing | None = None, budget: int = 240,
              popsize: int = 12, seed: int = 0, log=print) -> Voicing:
        """Practise `notes` for `budget` attempts, starting from the voicing
        (or from the IK teacher's shape if this is the first session)."""
        import cma
        notes = sorted(notes)
        if voicing is None:
            # a new voicing: try the teacher's fingerings, most comfortable
            # first, until one comes out clean (or keep the best attempt)
            best_v = None
            for choice in ik.rank_fingerings(self.kin, notes)[:MAX_FINGERINGS]:
                plan = ik.plan_chord(self.kin, notes, choice=choice)
                v = Voicing(self.hand, notes, plan.fingering,
                            plan.u_hover.tolist(), plan.u_press.tolist())
                log(f"  fingering {'-'.join(str(FINGER_NUMBER[f]) for f in v.fingering)}")
                v = self.learn(notes, v, budget, popsize, seed, log)
                if best_v is None or (v.mastery, v.score) > (best_v.mastery, best_v.score):
                    best_v = v
                if v.mastery >= 1.0:
                    break
            return best_v
        u_hover = np.array(voicing.u_hover)
        u_base = np.array(voicing.u_press)
        kin = self.kin

        def pose(x):
            return np.clip(u_base + x * self.scale, kin.lo, kin.hi)

        rng = np.random.default_rng(seed)

        def arrivals():
            # the hand never lands exactly on its hover pose in a real tune
            return [rng.normal(0, ARRIVAL_SLOP, len(u_base)) * self.scale
                    for _ in range(N_ARRIVALS)]

        def attempt(u_press, starts):
            rs = [self.trial(notes, u_hover, u_press, start_noise=n) for n in starts]
            worst = min(rs, key=lambda r: r.reward)      # judged on the worse take
            return float(np.mean([r.reward for r in rs])), worst

        first_reward, first = attempt(u_base, arrivals())
        best = (first_reward, np.zeros(len(u_base)), first)
        log(f"  {voicing.key}: start  reward {first_reward:+.2f}  "
            f"right {len(first.correct)}/{len(notes)}  wrong "
            f"{[piano.note_name(n) for n in first.wrong]}")
        es = cma.CMAEvolutionStrategy(np.zeros(len(u_base)), 1.5, {
            "popsize": popsize, "seed": seed + 1, "verbose": -9,
            "bounds": [-4, 4]})
        n = 0
        while n < budget and not (self.clean(best[2], notes) and n >= 3 * popsize):
            xs = es.ask()
            starts = arrivals()          # same arrivals for the whole generation
            scored = [attempt(pose(x), starts) for x in xs]
            es.tell(xs, [-sc for sc, _ in scored])
            n += len(xs) * N_ARRIVALS
            i = int(np.argmax([sc for sc, _ in scored]))
            if scored[i][0] > best[0]:
                best = (scored[i][0], np.array(xs[i]), scored[i][1])
            r = best[2]
            voicing.history.append([voicing.trials + n, round(best[0], 3),
                                    len(r.correct), len(r.wrong)])
        r = best[2]
        before = (voicing.mastery, voicing.score, voicing.u_press)
        voicing.u_press = pose(best[1]).tolist()
        voicing.trials += n
        voicing.mastery = self.mastery(voicing)
        voicing.score = round(best[0], 3)
        log(f"  {voicing.key}: after {n} tries  reward {best[0]:+.2f}  "
            f"right {len(r.correct)}/{len(notes)}  wrong "
            f"{[piano.note_name(n) for n in r.wrong]}  "
            f"mastery {voicing.mastery:.0%}")
        if voicing.trials > n and (voicing.mastery, voicing.score) < before[:2]:
            # a bad session doesn't erase what was already in the hands
            voicing.mastery, voicing.score, voicing.u_press = before
            log(f"  {voicing.key}: no better than last time; keeping the "
                f"previous version (mastery {voicing.mastery:.0%})")
        return voicing

    def mastery(self, v: Voicing, n: int = 8, seed: int = 123) -> float:
        """How reliably it plays clean when the hand arrives a bit off
        (+-3 mm arm, small wrist/finger slop) — 'is it in the hands yet?'"""
        rng = np.random.default_rng(seed)
        ok = 0
        for _ in range(n):
            noise = rng.normal(0, 0.5, len(v.u_press)) * self.scale * 0.75
            r = self.trial(v.notes, np.array(v.u_hover), np.array(v.u_press),
                           start_noise=noise)
            ok += self.clean(r, v.notes)
        return ok / n


class Library:
    """The vocabulary: practised voicings on disk, one JSON file."""

    def __init__(self, path: str):
        self.path = path
        self.items: dict[str, Voicing] = {}
        if os.path.exists(path):
            with open(path) as f:
                for k, v in json.load(f).items():
                    self.items[k] = Voicing(**v)

    def get(self, hand: str, notes) -> Voicing | None:
        return self.items.get(voicing_key(hand, notes))

    def put(self, v: Voicing) -> None:
        self.items[v.key] = v

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w") as f:
            json.dump({k: asdict(v) for k, v in sorted(self.items.items())},
                      f, indent=1)


def journal(path: str, entry: dict) -> None:
    """Append one practice-session line to the journal."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **entry}
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")
