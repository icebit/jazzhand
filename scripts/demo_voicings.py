"""Play a ii-V-I-VI turnaround with LH shells + RH rootless voicings, in physics.

    python scripts/demo_voicings.py --out out/demo.mp4
    python scripts/demo_voicings.py --viewer        # interactive MuJoCo viewer
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")   # headless; macOS uses its default

from jazzhand import piano, practice, scene  # noqa: E402
from jazzhand.player import Hit, Performance  # noqa: E402

N = piano.name_to_midi

# (LH shell, RH rootless upper structure)
VOICINGS = {
    "Dm9":    (["D3", "C4"], ["F4", "A4", "C5", "E5"]),
    "G13":    (["G2", "F3"], ["F4", "A4", "B4", "E5"]),
    "Cmaj9":  (["C3", "B3"], ["E4", "G4", "B4", "D5"]),
    "A7b13":  (["A2", "G3"], ["C#4", "F4", "G4", "Bb4"]),
    "C6/9":   (["C3", "E3"], ["A3", "D4", "G4"]),
}
PROGRESSION = ["Dm9", "G13", "Cmaj9", "A7b13", "Dm9", "G13", "C6/9"]


def charleston(progression, bars_per_chord=1):
    """Comp on beat 1 and the 'and' of 2 — the classic Charleston figure."""
    hits = []
    for i, name in enumerate(progression):
        lh, rh = VOICINGS[name]
        notes = {"lh": [N(n) for n in lh], "rh": [N(n) for n in rh]}
        bar = 4 * i * bars_per_chord
        if i == len(progression) - 1:
            hits.append(Hit(bar, 3.0, notes))          # let the last one ring
        else:
            hits.append(Hit(bar, 0.9, notes))
            hits.append(Hit(bar + 1.5, 0.45, notes))
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/demo_voicings.mp4")
    ap.add_argument("--bpm", type=float, default=96)
    ap.add_argument("--camera", default="hands",
                    help="model camera (player/side/top) or preset (hands, hands_front)")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--teacher", action="store_true",
                    help="ignore practised voicings; play the raw IK plans")
    args = ap.parse_args()

    sc = scene.build(hands=("left", "right"))
    lib_path = os.path.join(os.path.dirname(__file__), "..", "vocab",
                            "library.json")
    lib = None if args.teacher else practice.Library(lib_path)
    perf = Performance(sc, charleston(PROGRESSION), bpm=args.bpm, library=lib)
    for name, p in zip(PROGRESSION, perf.plans[::2]):
        print(f"{name:7s} LH {p['lh'].describe():22s} RH {p['rh'].describe()}")

    if args.viewer:
        import mujoco
        import mujoco.viewer
        d = mujoco.MjData(sc.model)
        with mujoco.viewer.launch_passive(sc.model, d) as v:
            import time
            while v.is_running():
                t0 = time.time()
                for h in sc.hands:
                    d.ctrl[perf.kin[h].acts] = perf.control(h, d.time)
                mujoco.mj_step(sc.model, d)
                v.sync()
                time.sleep(max(0, sc.model.opt.timestep - (time.time() - t0)))
        return

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    events = perf.run(args.out, camera=args.camera)
    print("score:", perf.score(events))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
