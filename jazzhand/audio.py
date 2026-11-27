"""Tiny additive 'electric-piano-ish' synth so renders come with sound.

Notes come from the physics: onset when a key passes the press threshold,
offset when it comes back up, velocity from the key's angular speed at onset.
"""
from __future__ import annotations

import wave

import numpy as np

SR = 44100


def midi_hz(n: int) -> float:
    return 440.0 * 2 ** ((n - 69) / 12)


def render(events, duration: float, sr: int = SR) -> np.ndarray:
    """events: list of (midi, t_on, t_off, velocity in 0..1)."""
    out = np.zeros(int((duration + 2.0) * sr))
    for midi, t_on, t_off, vel in events:
        f = midi_hz(midi)
        length = (t_off - t_on) + 0.6                 # release tail
        n = int(length * sr)
        t = np.arange(n) / sr
        # tine-like partials with faster decay up high
        decay = 1.2 + 0.02 * (midi - 40)
        tone = (np.sin(2 * np.pi * f * t)
                + 0.35 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-3 * t)
                + 0.12 * np.sin(2 * np.pi * 3.01 * f * t) * np.exp(-6 * t)
                + 0.08 * vel * np.sin(2 * np.pi * 7.1 * f * t) * np.exp(-25 * t))
        env = np.exp(-t * decay)
        rel = np.clip(1 - (t - (t_off - t_on)) / 0.15, 0, 1)   # damper
        env *= np.minimum(1.0, rel) * np.minimum(1.0, t / 0.003)
        s = int(t_on * sr)
        seg = (0.25 + 0.75 * vel) * 0.18 * tone * env
        out[s:s + n] += seg[: len(out) - s]
    peak = np.max(np.abs(out)) or 1.0
    return np.tanh(1.2 * out / peak) * 0.8


def write_wav(path: str, audio: np.ndarray, sr: int = SR) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
