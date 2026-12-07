"""Viterbi (Dynamic Programming) 5-finger pianist fingering solver.

Assigns ergonomic right-hand fingerings (th, ff, mf, rf, lf) across an entire
phrase of chords and single-note lines in <1 ms:
  - Keeps the arm quiet (minimises hand-center shifts)
  - Avoids dragging one finger across consecutive different notes
  - Supports natural thumb-under / finger-over scale crossings (1-2-3-1-2-3-4-5)
  - Discourages thumb/pinky on black keys when natural white-key alternatives exist
  - Respects the Shadow Hand's ~7th span
"""
from __future__ import annotations

import itertools

import numpy as np

from . import piano
from .scene import FINGERS

# Approximate rest x-offset (in semitone-equivalents) of each RH finger relative to middle finger
_FINGER_OFF = np.array([-4.0, -1.5, 0.0, 1.5, 3.5], dtype=np.float64)
# Max comfortable reach (semitones) between finger pairs (i < j) on Shadow Hand
_MAX_SPAN = {
    (0, 1): 6, (0, 2): 8, (0, 3): 10, (0, 4): 11,
    (1, 2): 4, (1, 3): 6, (1, 4): 8,
    (2, 3): 4, (2, 4): 6,
    (3, 4): 4,
}


def _hand_center(notes: list[int], fingers: tuple[int, ...]) -> float:
    return float(np.mean([n - _FINGER_OFF[f] for n, f in zip(notes, fingers)]))


def _static_cost(notes: list[int], fingers: tuple[int, ...]) -> float:
    cost = 0.0
    # Black-key thumb/pinky mild preference penalty
    for n, f in zip(notes, fingers):
        if piano.is_black(n):
            if f == 0:
                cost += 1.2
            elif f == 4:
                cost += 0.6
    # Pairwise span comfort
    for (n1, f1), (n2, f2) in zip(zip(notes, fingers), zip(notes[1:], fingers[1:])):
        dn = n2 - n1
        ideal = _FINGER_OFF[f2] - _FINGER_OFF[f1]
        max_s = _MAX_SPAN[(f1, f2)]
        if dn > max_s:
            cost += 12.0 * (dn - max_s)
        cost += 0.25 * abs(dn - ideal)
    return cost


def _transition_cost(
    prev_notes: list[int], prev_f: tuple[int, ...],
    cur_notes: list[int], cur_f: tuple[int, ...],
) -> float:
    c_prev = _hand_center(prev_notes, prev_f)
    c_cur = _hand_center(cur_notes, cur_f)
    shift = abs(c_cur - c_prev)
    cost = 0.55 * shift   # quiet-arm preference

    # Single-note melodic ergonomics
    if len(prev_notes) == 1 and len(cur_notes) == 1:
        dn = cur_notes[0] - prev_notes[0]
        f1, f2 = prev_f[0], cur_f[0]
        if dn != 0 and f1 == f2:
            # Strongly discourage dragging the same finger across different notes!
            cost += 3.5
        elif dn > 0:
            # Ascending: natural order f2 > f1, or thumb-under (f1 in 1..3 -> f2 == 0)
            if f2 > f1:
                cost += 0.15 * abs(dn - (_FINGER_OFF[f2] - _FINGER_OFF[f1]))
            elif f2 == 0 and f1 in (1, 2, 3) and 1 <= dn <= 3:
                cost += 0.6   # clean thumb-under crossing!
            else:
                cost += 2.5
        elif dn < 0:
            # Descending: natural order f2 < f1, or finger-over (f1 == 0 -> f2 in 1..3)
            adn = -dn
            if f2 < f1:
                cost += 0.15 * abs(adn - (_FINGER_OFF[f1] - _FINGER_OFF[f2]))
            elif f1 == 0 and f2 in (1, 2, 3) and 1 <= adn <= 3:
                cost += 0.6   # clean finger-over crossing!
            else:
                cost += 2.5
    else:
        # Chord / polyphonic voice-leading: reward keeping common tones on same finger
        prev_map = dict(zip(prev_notes, prev_f))
        for n, f in zip(cur_notes, cur_f):
            if n in prev_map:
                if prev_map[n] == f:
                    cost -= 0.4
                else:
                    cost += 0.6
    return cost


def solve_phrase_fingering(hits: list[list[int]]) -> list[list[str]]:
    """Return optimal RH finger names (e.g. [['th','ff','rf','lf'], ...]) for each hit."""
    if not hits:
        return []
    candidates: list[list[tuple[int, ...]]] = []
    for notes in hits:
        k = min(len(notes), 5)
        cands = list(itertools.combinations(range(5), k))
        candidates.append(cands)

    # Viterbi forward pass
    dp: list[np.ndarray] = []
    back: list[np.ndarray] = []
    c0 = np.array([_static_cost(hits[0], f) for f in candidates[0]], dtype=np.float64)
    dp.append(c0)
    back.append(np.zeros(len(candidates[0]), dtype=np.int64))

    for t in range(1, len(hits)):
        prev_c, cur_c = candidates[t - 1], candidates[t]
        scores = np.full(len(cur_c), np.inf, dtype=np.float64)
        bptr = np.zeros(len(cur_c), dtype=np.int64)
        for j, cf in enumerate(cur_c):
            sc = _static_cost(hits[t], cf)
            for i, pf in enumerate(prev_c):
                val = dp[t - 1][i] + sc + _transition_cost(hits[t - 1], pf, hits[t], cf)
                if val < scores[j]:
                    scores[j] = val
                    bptr[j] = i
        dp.append(scores)
        back.append(bptr)

    # Backtrack
    idx = int(np.argmin(dp[-1]))
    chosen = [candidates[-1][idx]]
    for t in range(len(hits) - 1, 0, -1):
        idx = int(back[t][idx])
        chosen.append(candidates[t - 1][idx])
    chosen.reverse()
    return [[FINGERS[f] for f in tup] for tup in chosen]
