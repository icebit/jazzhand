"""Zero-dependency Standard MIDI File (.mid) parser and jazz phrase slicer.

Drops any `.mid` files placed in `data/midis/` straight into:
  1. `music.TRANSCRIPTIONS` (clean 4-bar phrases sized for the Shadow Hand's
     ~7th span and 32-key right-hand window), and
  2. The real-jazz phrase corpus used by the Adversarial Jazz Discriminator (AMP).
"""
from __future__ import annotations

import glob
import os
import struct
from collections import defaultdict

import numpy as np


def _read_vlq(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos


def parse_midi(path: str) -> list[tuple[float, float, int, float]]:
    """Parse a Standard MIDI File into sorted (beat, dur_beats, midi, vel_0_1)."""
    with open(path, "rb") as f:
        data = f.read()

    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError(f"Not a valid MIDI file: {path}")
    hdr_len, _fmt, n_tracks, division = struct.unpack(">IHHH", data[4:14])
    if division & 0x8000:
        raise ValueError(f"SMPTE division not supported: {path}")
    tpb = float(division)
    pos = 8 + hdr_len

    all_notes: list[tuple[float, float, int, float]] = []
    for _ in range(n_tracks):
        if pos + 8 > len(data):
            break
        chunk_id = data[pos:pos + 4]
        chunk_len = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        end = pos + 8 + chunk_len
        p = pos + 8
        pos = end
        if chunk_id != b"MTrk":
            continue

        tick = 0
        running_status = 0
        active: dict[tuple[int, int], tuple[int, int]] = {}  # (ch, note) -> (tick, vel)

        while p < end:
            delta, p = _read_vlq(data, p)
            tick += delta
            if p >= end:
                break
            b = data[p]
            if b & 0x80:
                status = b
                p += 1
                if status < 0xF0:
                    running_status = status
            else:
                status = running_status

            hi_nib = status & 0xF0
            if hi_nib == 0x90:  # Note On
                note, vel = data[p], data[p + 1]
                p += 2
                ch = status & 0x0F
                if ch == 9:  # skip percussion channel
                    continue
                if vel > 0:
                    if (ch, note) in active:
                        t0, v0 = active.pop((ch, note))
                        dur = max(0.05, (tick - t0) / tpb)
                        all_notes.append((t0 / tpb, dur, note, v0 / 127.0))
                    active[(ch, note)] = (tick, vel)
                else:
                    if (ch, note) in active:
                        t0, v0 = active.pop((ch, note))
                        dur = max(0.05, (tick - t0) / tpb)
                        all_notes.append((t0 / tpb, dur, note, v0 / 127.0))
            elif hi_nib == 0x80:  # Note Off
                note = data[p]
                p += 2
                ch = status & 0x0F
                if (ch, note) in active:
                    t0, v0 = active.pop((ch, note))
                    dur = max(0.05, (tick - t0) / tpb)
                    all_notes.append((t0 / tpb, dur, note, v0 / 127.0))
            elif hi_nib in (0xA0, 0xB0, 0xE0):
                p += 2
            elif hi_nib in (0xC0, 0xD0):
                p += 1
            elif status == 0xFF:  # Meta event
                _meta_type = data[p]
                p += 1
                mlen, p = _read_vlq(data, p)
                p += mlen
            elif status in (0xF0, 0xF7):  # SysEx
                slen, p = _read_vlq(data, p)
                p += slen
            else:
                break

        for (_ch, note), (t0, v0) in active.items():
            dur = max(0.1, (tick - t0) / tpb)
            all_notes.append((t0 / tpb, dur, note, v0 / 127.0))

    all_notes.sort(key=lambda x: (x[0], x[2]))
    return all_notes


def _fit_rh_window(notes: list[tuple[float, float, int, float]],
                   lo: int = 53, hi: int = 84,
                   max_span: int = 11) -> list[tuple[float, float, int, float]]:
    """Keep right-hand / upper-register notes and trim chords to the ~7th span."""
    if not notes:
        return []
    # Keep upper half (RH) when both hands are present
    rh = [n for n in notes if n[2] >= 55]
    if len(rh) < 6:
        rh = list(notes)
    # Shift by octaves if median sits outside comfortable middle of [lo, hi]
    med = float(np.median([n[2] for n in rh]))
    shift = 0
    while med + shift < lo + 6:
        shift += 12
    while med + shift > hi - 6:
        shift -= 12

    # Group near-simultaneous onsets (within 0.06 beats) and enforce max_span & <=4 notes
    buckets: dict[int, list[tuple[float, float, int, float]]] = defaultdict(list)
    for b, d, m, v in rh:
        m2 = m + shift
        if lo <= m2 <= hi:
            buckets[round(b * 16)].append((b, min(d, 2.5), m2, float(np.clip(v, 0.15, 1.0))))

    cleaned: list[tuple[float, float, int, float]] = []
    for k in sorted(buckets):
        grp = sorted(buckets[k], key=lambda x: x[2], reverse=True)  # keep top melody notes
        kept: list[tuple[float, float, int, float]] = []
        top = grp[0][2]
        seen_m: set[int] = set()
        for item in grp:
            if item[2] in seen_m:
                continue
            if top - item[2] <= max_span and len(kept) < 4:
                kept.append(item)
                seen_m.add(item[2])
        cleaned.extend(reversed(kept))
    return cleaned


def load_midi_corpus(
    midi_dir: str = "data/midis",
    lo: int = 53,
    hi: int = 84,
    length_beats: float = 16.0,
    stride_beats: float = 8.0,
) -> list[tuple[str, list[tuple[float, float, int, float]]]]:
    """Slice all `.mid` files in `midi_dir` into clean 16-beat jazz phrases."""
    if not os.path.isdir(midi_dir):
        return []
    paths = sorted(glob.glob(os.path.join(midi_dir, "*.mid"))
                   + glob.glob(os.path.join(midi_dir, "*.midi")))
    phrases: list[tuple[str, list[tuple[float, float, int, float]]]] = []
    for path in paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            raw = parse_midi(path)
        except Exception:
            continue
        if not raw:
            continue
        max_b = max(n[0] for n in raw)
        b0 = 0.0
        idx = 0
        while b0 + length_beats <= max_b + 0.5:
            win = [(b - b0, d, m, v) for b, d, m, v in raw
                   if b0 <= b < b0 + length_beats]
            fit = _fit_rh_window(win, lo=lo, hi=hi)
            # Keep musically active phrases (not empty intros or chaotic 200-note sweeps)
            if 10 <= len(fit) <= 75:
                phrases.append((f"{stem}_{idx:02d}", fit))
                idx += 1
            b0 += stride_beats
    return phrases
