"""Builds the full scene: piano + one or two Shadow Hands on movable carriages.

Each hand is mounted on a 3-axis carriage (slide x along the keyboard, y in/out,
z up/down) standing in for the pianist's arm. Hand bodies are gravity-compensated
(the "arm" holds the hand's weight), so the policy spends effort on playing,
not on holding itself up.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import piano

_HERE = os.path.dirname(os.path.abspath(__file__))
MENAGERIE_HAND_DIR = os.environ.get(
    "SHADOW_HAND_DIR",
    os.path.join(_HERE, "..", "third_party", "shadow_hand"))

# rotation taking the Menagerie hand frame (fingers +x, palm up) to
# fingers pointing into the keys (+y) with the palm facing down.
_HAND_QUAT = [0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0]
FINGERS = ["th", "ff", "mf", "rf", "lf"]          # thumb .. little finger
FINGER_NUMBER = {"th": 1, "ff": 2, "mf": 3, "rf": 4, "lf": 5}

MOUNT_Y = -0.29
MOUNT_Z = 0.075
SLIDE_RANGES = {"x": (-0.60, 0.60), "y": (-0.10, 0.08), "z": (-0.055, 0.06)}

# Free-camera presets (lookat, distance, azimuth deg, elevation deg) for renders,
# alongside the model's fixed cameras. "hands" is a 3/4 view from the far side
# of the piano: fingers, which keys are down, and the forearm mounts out of the
# way (low notes appear on the right).
CAMERA_PRESETS = {
    "hands": ([-0.02, 0.04, 0.03], 0.60, -55, -42),
    "hands_front": ([-0.02, 0.04, 0.03], 0.55, -90, -55),
}


def camera(name):
    """A model camera name, or a preset turned into an mjvCamera."""
    if name not in CAMERA_PRESETS:
        return name
    lookat, dist, az, el = CAMERA_PRESETS[name]
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    return cam


@dataclass
class Scene:
    model: mujoco.MjModel
    layout: list[piano.KeyInfo]
    hands: list[str]                       # e.g. ["rh"] or ["lh", "rh"]
    home_x: dict = field(default_factory=dict)

    def tip_site(self, hand: str, finger: str) -> int:
        return self.model.site(f"{hand}_{finger}tip").id

    def hand_actuators(self, hand: str) -> np.ndarray:
        return np.array([i for i in range(self.model.nu)
                         if self.model.actuator(i).name.startswith(hand + "_")])


def _add_hand(spec: mujoco.MjSpec, side: str, home_x: float,
              forearm_roll: bool = False) -> None:
    hand = "rh" if side == "right" else "lh"
    child = mujoco.MjSpec.from_file(
        os.path.join(MENAGERIE_HAND_DIR, f"{side}_hand.xml"))
    child.meshdir = os.path.join(MENAGERIE_HAND_DIR, "assets")
    # both hands ship identically-named meshes/materials: namespace them
    for mesh in child.meshes:
        mesh.name = f"{hand}_{mesh.name}"
    for mat in child.materials:
        mat.name = f"{hand}_{mat.name}"
    for g in child.geoms:
        if g.meshname:
            g.meshname = f"{hand}_{g.meshname}"
        if g.material:
            g.material = f"{hand}_{g.material}"

    base = spec.worldbody.add_body(name=f"{hand}_carriage",
                                   pos=[home_x, MOUNT_Y, MOUNT_Z])
    for axis, vec in zip("xyz", np.eye(3)):
        lo, hi = SLIDE_RANGES[axis]
        base.add_joint(name=f"{hand}_slide_{axis}",
                       type=mujoco.mjtJoint.mjJNT_SLIDE, axis=vec,
                       range=[lo, hi], damping=80.0, armature=0.1)
    if forearm_roll:
        # Forearm pronation/supination (roll around keyboard depth axis +y)
        base.add_joint(name=f"{hand}_roll",
                       type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0],
                       range=[-0.6, 0.6], damping=4.0, armature=0.02)
    frame = base.add_frame(quat=_HAND_QUAT)
    spec.attach(child, frame=frame, prefix="")

    for axis in "xyz":
        lo, hi = SLIDE_RANGES[axis]
        act = spec.add_actuator(name=f"{hand}_A_slide_{axis}",
                                target=f"{hand}_slide_{axis}",
                                trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=4000.0, kv=150.0)
        act.ctrlrange = [lo, hi]
        act.forcerange = [-400, 400]
    if forearm_roll:
        act = spec.add_actuator(name=f"{hand}_A_roll",
                                target=f"{hand}_roll",
                                trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=80.0, kv=8.0)
        act.ctrlrange = [-0.6, 0.6]
        act.forcerange = [-30, 30]

    # the wrist is the pianist's stable base: Menagerie's wrist (kp 8-10) folds
    # under the reaction force of a few keys and rocks the hand off the outer
    # fingers. Stiffen it; fingers keep their soft defaults (they're the springs).
    for name in ("WRJ1", "WRJ2"):
        act = spec.actuator(f"{hand}_A_{name}")
        act.gainprm[0] = 60.0
        act.biasprm[1] = -60.0
        act.forcerange = [-30, 30]

    # fingertip sites on the skin patch that actually touches a key when the
    # finger is curled (measured from the distal collision meshes), so IK aims
    # the real contact point rather than the middle of the phalanx
    for f in FINGERS:
        # (the left thumb's mesh is mirrored in its local x)
        th_x = 0.006 if side == "right" else -0.006
        pos = [th_x, 0.004, 0.030] if f == "th" else [0, 0.003, 0.029]
        spec.body(f"{hand}_{f}distal").add_site(
            name=f"{hand}_{f}tip", pos=pos, size=[0.004, 0, 0],
            rgba=[1, 0.3, 0.2, 1], group=4)

    for b in spec.bodies:
        if b.name.startswith(hand + "_"):
            b.gravcomp = 1.0


def build(hands=("right",), lo: int = piano.LOWEST_MIDI,
          hi: int = piano.HIGHEST_MIDI, home=None,
          forearm_roll: bool = False, pyramidal: bool = False) -> Scene:
    """hands: subset of ("left", "right"). home: dict side->x of carriage origin."""
    home = home or {"right": 0.09, "left": -0.25}
    spec = mujoco.MjSpec()
    spec.modelname = "jazzhand"
    spec.compiler.degree = False          # all angles below are radians
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = (mujoco.mjtCone.mjCONE_PYRAMIDAL if pyramidal
                        else mujoco.mjtCone.mjCONE_ELLIPTIC)
    spec.option.impratio = 10
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]

    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.22, 0.24, 0.30], rgb2=[0.02, 0.02, 0.03],
                     width=512, height=512)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.12, 0.12, 0.14], rgb2=[0.10, 0.10, 0.12],
                     width=300, height=300)
    floor_mat = spec.add_material(name="floor", reflectance=0.15,
                                  texrepeat=[8, 8])
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[3, 3, 0.1], pos=[0, 0, -0.75],
                            material="floor", contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[0, -0.6, 1.2], dir=[0, 0.4, -1],
                             diffuse=[0.7, 0.7, 0.7], castshadow=True)
    spec.worldbody.add_light(pos=[0.8, 0.4, 0.9], dir=[-0.6, -0.3, -1],
                             diffuse=[0.3, 0.3, 0.35], castshadow=False)

    layout = piano.add_piano(spec, lo, hi)
    order = [s for s in ("left", "right") if s in hands]
    for side in order:
        _add_hand(spec, side, home[side], forearm_roll=forearm_roll)

    # cameras: over-the-shoulder, side profile, and a top-down "teaching" view
    spec.worldbody.add_camera(name="player", pos=[0.05, -0.62, 0.42],
                              xyaxes=[1, 0, 0, 0, 0.55, 0.835])
    spec.worldbody.add_camera(name="side", pos=[0.55, -0.05, 0.16],
                              xyaxes=[0.1, 1, 0, -0.18, 0.02, 1])
    spec.worldbody.add_camera(name="top", pos=[0.05, 0.02, 0.65],
                              xyaxes=[1, 0, 0, 0, 1, 0])

    model = spec.compile()
    return Scene(model, layout, ["lh" if s == "left" else "rh" for s in order],
                 {("lh" if s == "left" else "rh"): home[s] for s in order})


class TactileReader:
    """Reads per-finger contact against white/black keys directly from MuJoCo contacts.

    Returns a (5, 3) float32 array per hand:
      [touching_white, touching_black, normalised_normal_force]
    for fingers [th, ff, mf, rf, lf]. Lets the hand feel keyboard topography.
    """

    def __init__(self, scene: Scene, hand: str):
        m = scene.model
        self.m = m
        self.geom_to_finger: dict[int, int] = {}
        for g in range(m.ngeom):
            bname = m.body(m.geom_bodyid[g]).name
            if not bname.startswith(hand + "_"):
                continue
            rest = bname[len(hand) + 1:]
            for fi, f in enumerate(FINGERS):
                if rest.startswith(f):
                    self.geom_to_finger[g] = fi
                    break
        self.key_geom_black: dict[int, bool] = {}
        for k in scene.layout:
            gid = m.geom(f"keyg_{k.midi}").id
            self.key_geom_black[gid] = k.black
        self._wrench = np.zeros(6, dtype=np.float64)

    def read(self, data: mujoco.MjData) -> np.ndarray:
        out = np.zeros((len(FINGERS), 3), dtype=np.float32)
        for ci in range(data.ncon):
            con = data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            fi = self.geom_to_finger.get(g1)
            is_black = self.key_geom_black.get(g2)
            if fi is None or is_black is None:
                fi = self.geom_to_finger.get(g2)
                is_black = self.key_geom_black.get(g1)
            if fi is None or is_black is None:
                continue
            mujoco.mj_contactForce(self.m, data, ci, self._wrench)
            fn = float(abs(self._wrench[0]))
            out[fi, 1 if is_black else 0] = 1.0
            out[fi, 2] = min(1.0, out[fi, 2] + fn / 15.0)
        return out
