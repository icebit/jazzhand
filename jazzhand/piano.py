"""Procedural 88-key piano for MuJoCo.

Coordinate frame (world):
  x  -> along the keyboard, low notes at -x, high notes at +x
  y  -> into the keyboard: key fronts at y=0, the pianist sits at y<0
  z  -> up

Each key is a lever on a hinge far behind the visible key (like a real action),
with a preloaded return spring. A key counts as "down" once it travels past
PRESS_FRACTION of its range.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

LOWEST_MIDI = 21   # A0
HIGHEST_MIDI = 108  # C8

WHITE_PITCH = 0.0235          # distance between white key centres (m)
WHITE_W = 0.0225              # visible width
WHITE_L = 0.150
WHITE_H = 0.020
BLACK_W = 0.0125
BLACK_L = 0.095
BLACK_H = 0.012               # height above white key tops
HINGE_Y = 0.30                # pivot point behind the keys
KEY_RANGE = 0.035             # rad -> ~10 mm drop at the white key front
PRESS_FRACTION = 0.5
SPRING_K = 3.0                # N*m/rad
SPRING_PRELOAD = -0.02        # springref below the rest stop => preload
KEY_DAMPING = 0.05

KEY_CONTYPE = 2               # keys collide with hands but not each other
KEY_CONAFFINITY = 1
STATIC_CONTYPE = 4            # keybed/fallboard: hit hands, never the keys

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_BLACK_PCS = {1, 3, 6, 8, 10}


def is_black(midi: int) -> bool:
    return midi % 12 in _BLACK_PCS


def note_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def name_to_midi(name: str) -> int:
    """'C4' -> 60, 'Bb3' -> 58, 'F#5' -> 78."""
    flats = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb"}
    i = 2 if len(name) > 1 and name[1] in "#b" else 1
    pc, octave = name[:i], int(name[i:])
    pc = flats.get(pc, pc)
    return NOTE_NAMES.index(pc) + 12 * (octave + 1)


@dataclass(frozen=True)
class KeyInfo:
    midi: int
    black: bool
    x: float          # key centre along the keyboard
    top_z: float      # height of the playing surface at rest
    front_y: float    # y of the key's front edge
    length: float

    @property
    def press_point(self) -> np.ndarray:
        """Where a fingertip should land on this key (at rest height)."""
        y = self.front_y + (0.030 if self.black else 0.022)
        return np.array([self.x, y, self.top_z])


def key_layout(lo: int = LOWEST_MIDI, hi: int = HIGHEST_MIDI) -> list[KeyInfo]:
    """Key geometry for MIDI notes lo..hi, centred so middle C is at x≈0."""
    # white-key index of every note, counting from A0
    keys, white_idx = [], {}
    w = 0
    for midi in range(LOWEST_MIDI, HIGHEST_MIDI + 1):
        if not is_black(midi):
            white_idx[midi] = w
            w += 1
    c4_x = white_idx[60] * WHITE_PITCH
    for midi in range(lo, hi + 1):
        if is_black(midi):
            # sits on the boundary between its two white neighbours
            x = (white_idx[midi - 1] + 0.5) * WHITE_PITCH - c4_x
            keys.append(KeyInfo(midi, True, x, WHITE_H + BLACK_H,
                                WHITE_L - BLACK_L, BLACK_L))
        else:
            x = white_idx[midi] * WHITE_PITCH - c4_x
            keys.append(KeyInfo(midi, False, x, WHITE_H, 0.0, WHITE_L))
    return keys


def add_piano(spec: mujoco.MjSpec, lo: int = LOWEST_MIDI,
              hi: int = HIGHEST_MIDI) -> list[KeyInfo]:
    """Adds keys (bodies 'key_<midi>', joints 'keyj_<midi>') to spec.worldbody."""
    layout = key_layout(lo, hi)
    white_mat = spec.add_material(name="ivory", rgba=[0.95, 0.94, 0.90, 1],
                                  specular=0.3, shininess=0.6)
    black_mat = spec.add_material(name="ebony", rgba=[0.05, 0.05, 0.06, 1],
                                  specular=0.6, shininess=0.9)
    case_mat = spec.add_material(name="case", rgba=[0.08, 0.07, 0.07, 1],
                                 specular=0.5, shininess=0.8)
    wb = spec.worldbody

    x_lo, x_hi = layout[0].x - WHITE_PITCH, layout[-1].x + WHITE_PITCH
    # keybed + fallboard (static, collide with hands only)
    wb.add_geom(name="keybed", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[(x_hi - x_lo) / 2 + 0.03, 0.16, 0.01],
                pos=[(x_hi + x_lo) / 2, 0.10, -0.012], material="case",
                contype=STATIC_CONTYPE, conaffinity=1)
    wb.add_geom(name="fallboard", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[(x_hi - x_lo) / 2 + 0.03, 0.03, 0.035],
                pos=[(x_hi + x_lo) / 2, WHITE_L + 0.035, 0.035],
                material="case", contype=STATIC_CONTYPE, conaffinity=1)
    for side in (x_lo - 0.02, x_hi + 0.02):
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.015, 0.11, 0.035],
                    pos=[side, 0.075, 0.035], material="case")

    for k in layout:
        if k.black:
            half = [BLACK_W / 2, BLACK_L / 2, BLACK_H / 2 + 0.002]
            centre_z = WHITE_H + BLACK_H / 2 - 0.002
            mat = "ebony"
        else:
            half = [WHITE_W / 2, WHITE_L / 2, WHITE_H / 2]
            centre_z = WHITE_H / 2
            mat = "ivory"
        centre_y = k.front_y + k.length / 2
        body = wb.add_body(name=f"key_{k.midi}", pos=[k.x, HINGE_Y, centre_z],
                           gravcomp=1.0)   # counterweighted action
        body.add_joint(name=f"keyj_{k.midi}", type=mujoco.mjtJoint.mjJNT_HINGE,
                       axis=[1, 0, 0], range=[0, KEY_RANGE],
                       stiffness=SPRING_K, springref=SPRING_PRELOAD,
                       damping=KEY_DAMPING, armature=0.001)
        body.add_geom(name=f"keyg_{k.midi}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=half, pos=[0, centre_y - HINGE_Y, 0], material=mat,
                      mass=0.05 if k.black else 0.08,
                      contype=KEY_CONTYPE, conaffinity=KEY_CONAFFINITY,
                      friction=[1.0, 0.005, 0.0001])
    return layout


class KeyReader:
    """Reads key state (down / not down) and press depth from simulation."""

    def __init__(self, model: mujoco.MjModel, layout: list[KeyInfo]):
        self.layout = layout
        self.midis = np.array([k.midi for k in layout])
        self.qadr = np.array([model.jnt_qposadr[model.joint(f"keyj_{k.midi}").id]
                              for k in layout])
        self.threshold = PRESS_FRACTION * KEY_RANGE

    def depth(self, data: mujoco.MjData) -> np.ndarray:
        """Normalised travel of every key in [0, 1]."""
        return np.clip(data.qpos[self.qadr] / KEY_RANGE, 0, 1)

    def down(self, data: mujoco.MjData) -> np.ndarray:
        return data.qpos[self.qadr] > self.threshold

    def notes_down(self, data: mujoco.MjData) -> set[int]:
        return set(self.midis[self.down(data)].tolist())
