"""Inverse kinematics in *actuator space* + a physics-aware fingering search.

The decision variable is the control vector of one hand (carriage slides, wrist,
fingers). Coupled distal joints (J1/J2, driven by one tendon actuator in the
Shadow Hand) are split evenly, which is how they behave unloaded.

`plan_chord` tries every way of assigning the chord's notes to fingers (in
keyboard order) and keeps the one the hand can reach most comfortably. That is
the seed of the "hand shapes the music" idea: the fingering cost is a real
property of the body, not a lookup table.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import mujoco
import numpy as np

from . import piano
from .scene import FINGERS, Scene

PAD_OFFSET = 0.003       # tip site sits just inside the skin it presses with
PRESS_DEPTH = 0.022      # press target below first contact (> key travel,
                         # so the finger stays loaded on the keybed like a real press)
HOVER_HEIGHT = 0.032     # lift above the press pose between chords
CLEARANCE_Z = 0.050      # free fingers stay above this height
TIP_WEIGHT = 8.0         # tip accuracy vs. the relaxed-hand prior


class HandKinematics:
    def __init__(self, scene: Scene, hand: str):
        self.scene, self.hand = scene, hand
        m = scene.model
        self.m, self.d = m, mujoco.MjData(m)
        self.acts = scene.hand_actuators(hand)
        self.lo = m.actuator_ctrlrange[self.acts, 0].copy()
        self.hi = m.actuator_ctrlrange[self.acts, 1].copy()
        # actuator -> list of (qpos address, coefficient)
        self.qmap = []
        for a in self.acts:
            if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
                j = m.actuator_trnid[a, 0]
                self.qmap.append([(m.jnt_qposadr[j], 1.0)])
            else:  # fixed tendon J1+J2 -> split evenly
                t = m.actuator_trnid[a, 0]
                adr, num = m.tendon_adr[t], m.tendon_num[t]
                joints = m.wrap_objid[adr:adr + num]
                self.qmap.append([(m.jnt_qposadr[j], 1.0 / num) for j in joints])
        self.tips = {f: scene.tip_site(hand, f) for f in FINGERS}
        self.names = [m.actuator(a).name for a in self.acts]
        # actuator indices (into self.acts) owned by each finger
        self.finger_idx = {f: np.array([i for i, n in enumerate(self.names)
                                        if f"_A_{f.upper()}J" in n])
                           for f in FINGERS}
        self.u_neutral = self._neutral()
        # per-actuator stiffness of the 'stay relaxed' prior: the arm (slides)
        # moves freely, the wrist prefers to stay straight
        self.reg = np.array([0.0005 if "slide" in n else
                             0.3 if "WRJ" in n else 0.02 for n in self.names])

    def _neutral(self) -> np.ndarray:
        """A relaxed, curved pianist hand."""
        u = np.zeros(len(self.acts))
        for i, n in enumerate(self.names):
            if n.endswith("J3"):
                u[i] = 0.55
            elif n.endswith("J0"):
                u[i] = 0.9
            elif n.endswith("THJ4"):
                u[i] = 0.6
            elif n.endswith("THJ5"):
                u[i] = 0.3 if self.hand == "rh" else -0.3
            elif n.endswith("WRJ2"):
                u[i] = 0.0
        return np.clip(u, self.lo, self.hi)

    def tip_positions(self, u: np.ndarray) -> dict:
        self.d.qpos[:] = 0
        for ui, entries in zip(u, self.qmap):
            for adr, c in entries:
                self.d.qpos[adr] = ui * c
        mujoco.mj_kinematics(self.m, self.d)
        return {f: self.d.site_xpos[s].copy() for f, s in self.tips.items()}

    def solve(self, targets: dict, u0=None, iters: int = 120):
        """targets: finger -> xyz to press. Other fingers are kept clear.
        Returns (u, residual)."""
        u = (self.u_neutral if u0 is None else u0).copy()
        # start the carriage roughly above the notes
        if targets:
            xs = np.mean([t[0] for t in targets.values()])
            ix = self.names.index(f"{self.hand}_A_slide_x")
            u[ix] = np.clip(xs - self.scene.home_x[self.hand], self.lo[ix], self.hi[ix])
        reg = self.reg
        for _ in range(iters):
            r, J = self._residual_jac(u, targets)
            # damped least squares with a pull toward the neutral hand
            A = J.T @ J + np.diag(reg)
            g = J.T @ r + reg * (u - self.u_neutral) * 0.1
            du = -np.linalg.solve(A + 1e-4 * np.eye(len(u)), g)
            u = np.clip(u + np.clip(du, -0.1, 0.1), self.lo, self.hi)
            if np.linalg.norm(du) < 1e-5:
                break
        r, _ = self._residual_jac(u, targets, jac=False)
        return u, float(np.sqrt(np.mean(r ** 2)))

    def _residual(self, u, targets):
        tips = self.tip_positions(u)
        res = []
        for f in FINGERS:
            if f in targets:
                # x and z are exact; y may land anywhere in a band along the
                # key (long fingers play deeper than the thumb, like a pianist)
                t = targets[f]
                ylo, yhi = (t[1], t[1]) if len(t) == 3 else (t[3], t[4])
                dy = tips[f][1] - np.clip(tips[f][1], ylo, yhi)
                res.extend(TIP_WEIGHT * np.array(
                    [tips[f][0] - t[0], dy, tips[f][2] - t[2]]))
            else:  # free finger: only penalise being too low
                res.append(min(0.0, tips[f][2] - CLEARANCE_Z))
        return np.array(res)

    def _residual_jac(self, u, targets, jac=True, eps=1e-4):
        r0 = self._residual(u, targets)
        if not jac:
            return r0, None
        J = np.zeros((len(r0), len(u)))
        for i in range(len(u)):
            du = np.zeros_like(u)
            du[i] = eps
            J[:, i] = (self._residual(u + du, targets) - r0) / eps
        return r0, J


@dataclass
class ChordPlan:
    hand: str
    notes: list[int]
    fingering: list[str]         # finger per note, keyboard order
    u_press: np.ndarray
    u_hover: np.ndarray
    residual: float
    u_touch: np.ndarray | None = None   # skin on the keys, before the press

    def describe(self) -> str:
        return " ".join(f"{piano.note_name(n)}:{f}"
                        for n, f in zip(self.notes, self.fingering))


def key_target(key: piano.KeyInfo, dz: float) -> np.ndarray:
    """IK target for a tip on this key: (x, y, z, y_min, y_max). The tip may
    land anywhere in [y_min, y_max] along the key; white keys stop short of the
    black keys so the finger doesn't clip them."""
    p = key.press_point
    lo = key.front_y + 0.012
    hi = key.front_y + (0.065 if key.black else 0.030)
    return np.array([p[0], p[1], p[2] + dz, lo, hi])


def rank_fingerings(kin: HandKinematics, notes: list[int], u_prev=None):
    """Every finger assignment (in keyboard order) for the notes, most
    comfortable first: [(cost, fingering, u_touch, residual), ...]."""
    layout = {k.midi: k for k in kin.scene.layout}
    notes = sorted(notes)
    order = FINGERS if kin.hand == "rh" else FINGERS[::-1]   # low -> high
    ranked = []
    for combo in itertools.combinations(order, len(notes)):
        targets = {f: key_target(layout[n], PAD_OFFSET)   # skin touching the key
                   for n, f in zip(notes, combo)}
        u, res = kin.solve(targets, u0=u_prev)
        # prefer fingerings that also stay near a relaxed hand
        cost = res + 0.002 * np.linalg.norm(u - kin.u_neutral)
        ranked.append((cost, list(combo), u, res))
    return sorted(ranked, key=lambda r: r[0])


def plan_chord(kin: HandKinematics, notes: list[int], u_prev=None,
               choice: tuple | None = None) -> ChordPlan:
    """Choose a fingering + pose for up to 5 simultaneous notes. `choice` is
    an entry of rank_fingerings() to use instead of the most comfortable."""
    layout = {k.midi: k for k in kin.scene.layout}
    notes = sorted(notes)
    ix = kin.names.index(f"{kin.hand}_A_slide_z")
    _, fingering, u_touch, res = choice or rank_fingerings(kin, notes, u_prev)[0]
    # press: same assignment, whole-hand IK to below the key bottom. The stiff
    # wrist/arm holds the shape; fingers that bottom out first just give at
    # their (soft) joints instead of tipping the hand off the others.
    targets = {f: key_target(layout[n], PAD_OFFSET - PRESS_DEPTH)
               for n, f in zip(notes, fingering)}
    u_press, _ = kin.solve(targets, u0=u_touch)
    u_hover = u_touch.copy()
    u_hover[ix] = min(u_hover[ix] + HOVER_HEIGHT, kin.hi[ix])
    return ChordPlan(kin.hand, notes, fingering, u_press, u_hover, res, u_touch)
