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

PRESS_DEPTH = 0.010      # how far below the key surface to aim a pressing tip
HOVER_HEIGHT = 0.032     # lift above the press pose between chords
CLEARANCE_Z = 0.050      # free fingers stay above this height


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
                res.extend(3.0 * (tips[f] - targets[f]))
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

    def describe(self) -> str:
        return " ".join(f"{piano.note_name(n)}:{f}"
                        for n, f in zip(self.notes, self.fingering))


def plan_chord(kin: HandKinematics, notes: list[int], u_prev=None) -> ChordPlan:
    """Choose a fingering + pose for up to 5 simultaneous notes."""
    layout = {k.midi: k for k in kin.scene.layout}
    notes = sorted(notes)
    order = FINGERS if kin.hand == "rh" else FINGERS[::-1]   # low -> high
    best = None
    ix = kin.names.index(f"{kin.hand}_A_slide_z")
    for combo in itertools.combinations(order, len(notes)):
        targets = {}
        for n, f in zip(notes, combo):
            p = layout[n].press_point.copy()
            p[2] -= PRESS_DEPTH
            targets[f] = p
        u, res = kin.solve(targets, u0=u_prev)
        # prefer fingerings that also stay near a relaxed hand
        cost = res + 0.002 * np.linalg.norm(u - kin.u_neutral)
        if best is None or cost < best[0]:
            best = (cost, list(combo), u, res)
    _, fingering, u, res = best
    u_hover = u.copy()
    u_hover[ix] = min(u_hover[ix] + HOVER_HEIGHT, kin.hi[ix])
    # fingers that press also open slightly while hovering
    return ChordPlan(kin.hand, notes, fingering, u, u_hover, res)
