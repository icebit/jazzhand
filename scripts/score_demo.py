"""Score the demo voicings in physics, no rendering: the fast tuning loop.

    python scripts/score_demo.py            # score + every missed / extra note
    python scripts/score_demo.py --quiet    # score only
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from demo_voicings import PROGRESSION, charleston  # noqa: E402
from jazzhand import piano, practice, scene  # noqa: E402
from jazzhand.player import Performance  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpm", type=float, default=96)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--teacher", action="store_true",
                    help="ignore practised voicings; play the raw IK plans")
    args = ap.parse_args()

    t0 = time.time()
    sc = scene.build(hands=("left", "right"))
    lib_path = os.path.join(os.path.dirname(__file__), "..", "vocab",
                            "library.json")
    lib = None if args.teacher else practice.Library(lib_path)
    perf = Performance(sc, charleston(PROGRESSION), bpm=args.bpm, library=lib)
    t_plan = time.time() - t0
    events = perf.run(None)
    print(perf.score(events),
          f"(plan {t_plan:.0f}s, total {time.time() - t0:.0f}s)")
    if args.quiet:
        return

    tol = 0.12
    wanted = {}
    for hit, plan in zip(perf.hits, perf.plans):
        t = round(perf.beat_time(hit.beat), 3)
        for p in plan.values():
            if p is not None:
                wanted.setdefault(t, set()).update(p.notes)
    played = [(n, t0) for n, t0, _, _ in events]
    for n, t in played:
        if not any(abs(t - tw) < tol and n in ns for tw, ns in wanted.items()):
            print(f"  extra {piano.note_name(n):4s} t={t:.2f}")
    for tw, ns in sorted(wanted.items()):
        miss = [piano.note_name(n) for n in sorted(ns)
                if not any(pn == n and abs(pt - tw) < tol for pn, pt in played)]
        if miss:
            print(f"  miss  t={tw:.2f} {' '.join(miss)}")


if __name__ == "__main__":
    main()
