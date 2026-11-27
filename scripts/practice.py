"""Practise the demo voicings in physics and grow the vocabulary library.

    python scripts/practice.py                 # practise everything not yet mastered
    python scripts/practice.py --again         # another session on every voicing
    python scripts/practice.py --budget 3000   # tries per voicing per session

Each voicing starts from the IK teacher's hand shape, then CMA-ES adjusts it
by ear (which keys actually sounded). Results go to vocab/library.json, and one
line per session is appended to journal/practice.jsonl.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from demo_voicings import VOICINGS  # noqa: E402
from jazzhand import piano, practice, scene  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
LIBRARY = os.path.join(ROOT, "vocab", "library.json")
JOURNAL = os.path.join(ROOT, "journal", "practice.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--again", action="store_true",
                    help="practise voicings that are already mastered too")
    ap.add_argument("--only", help="practise just this chord name, e.g. G13")
    args = ap.parse_args()

    lib = practice.Library(LIBRARY)
    tutors = {}   # one single-hand scene per hand: faster physics
    for hand, side in (("lh", "left"), ("rh", "right")):
        tutors[hand] = practice.Practice(scene.build(hands=(side,)), hand)

    t0 = time.time()
    for name, (lh, rh) in VOICINGS.items():
        if args.only and name != args.only:
            continue
        for hand, notes in (("lh", lh), ("rh", rh)):
            midi = [piano.name_to_midi(n) for n in notes]
            v = lib.get(hand, midi)
            if v is not None and v.mastery >= 1.0 and not args.again:
                print(f"{name:7s} {hand}: already mastered, skipping")
                continue
            print(f"{name:7s} {hand}:")
            v = tutors[hand].learn(midi, v, budget=args.budget)
            lib.put(v)
            lib.save()
            last = v.history[-1] if v.history else [v.trials, None, None, None]
            practice.journal(JOURNAL, {
                "voicing": v.key, "chord": name, "fingering": v.fingering,
                "trials": v.trials, "reward": last[1], "correct": last[2],
                "wrong": last[3], "mastery": v.mastery})
    print(f"done in {time.time() - t0:.0f}s -> {os.path.relpath(LIBRARY, ROOT)}")


if __name__ == "__main__":
    main()
