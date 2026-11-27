"""Scripted performer: plans each voicing with IK, then *plays it in physics*.

Nothing here fakes the sound: notes are whatever keys the simulated fingers
actually push past the threshold. This is the 'teacher' baseline that learned
policies get compared against, and a quick way to audition voicings.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

import mujoco
import numpy as np

from . import audio, ik, piano
from .scene import Scene
from .scene import camera as scene_camera

RELEASE_T = 0.05
PRESS_T = 0.07
TRAVEL_LIFT = 0.025   # m, peak extra lift of the hand between voicings
LEAD_IN = 0.8        # s of silence before beat 0 to get the hands into place


@dataclass
class Hit:
    beat: float                 # start, in beats
    length: float               # in beats
    notes: dict                 # {"lh": [midi...], "rh": [midi...]}


def _smooth(a, b, s):
    s = np.clip(s, 0, 1)
    s = s * s * (3 - 2 * s)
    return a + (b - a) * s


class Performance:
    def __init__(self, scene: Scene, hits: list[Hit], bpm: float = 100,
                 lead_in: float = LEAD_IN, library=None):
        """library: a practice.Library. Voicings found there are played the
        way they were practised; anything else falls back to the IK teacher."""
        self.scene, self.hits, self.bpm = scene, hits, bpm
        self.library = library
        self.spb = 60.0 / bpm
        self.lead_in = lead_in
        self._plan()

    def beat_time(self, beat: float) -> float:
        """Simulation time (s) of a beat."""
        return self.lead_in + beat * self.spb

    def _plan(self):
        scene, hits = self.scene, self.hits
        self.kin = {h: ik.HandKinematics(scene, h) for h in scene.hands}
        self.plans = []           # per hit: {hand: ChordPlan or None}
        prev = {h: None for h in scene.hands}
        cache = {}
        for hit in hits:
            plan = {}
            for h in scene.hands:
                notes = hit.notes.get(h, [])
                key = (h, tuple(sorted(notes)))
                practised = self.library.get(h, notes) if (
                    notes and self.library) else None
                if notes and key in cache:                 # same voicing again
                    plan[h] = cache[key]
                elif practised is not None:
                    plan[h] = cache[key] = ik.ChordPlan(
                        h, practised.notes, practised.fingering,
                        np.array(practised.u_press), np.array(practised.u_hover),
                        0.0)
                elif notes:
                    plan[h] = cache[key] = ik.plan_chord(self.kin[h], notes, prev[h])
                if notes:
                    prev[h] = plan[h].u_press
                else:
                    plan[h] = None
            self.plans.append(plan)

    def control(self, hand: str, t: float) -> np.ndarray:
        """Piecewise-smooth target for one hand at time t (seconds)."""
        kin = self.kin[hand]
        hover_rest = kin.u_neutral.copy()
        hover_rest[kin.names.index(f"{hand}_A_slide_z")] += ik.HOVER_HEIGHT
        # find the active / upcoming hit for this hand
        idx = [i for i, p in enumerate(self.plans) if p[hand] is not None]
        if not idx:
            return hover_rest
        starts = [self.beat_time(self.hits[i].beat) for i in idx]
        ends = [self.beat_time(self.hits[i].beat + self.hits[i].length) for i in idx]
        nxt = next((k for k, s in enumerate(starts) if s - PRESS_T > t), None)
        cur = max((k for k, s in enumerate(starts) if s - PRESS_T <= t), default=None)
        if cur is not None:
            p = self.plans[idx[cur]][hand]
            s, e = starts[cur], ends[cur]
            if t < s:                                    # pressing down
                return _smooth(p.u_hover, p.u_press, (t - (s - PRESS_T)) / PRESS_T)
            if t < e:                                    # holding
                return p.u_press
            if t < e + RELEASE_T:                        # lifting
                return _smooth(p.u_press, p.u_hover, (t - e) / RELEASE_T)
            last = p.u_hover
            t_free = e + RELEASE_T
        else:   # before the first note: already waiting over the first voicing
            return self.plans[idx[0]][hand].u_hover
        if nxt is None:
            return last
        target = self.plans[idx[nxt]][hand].u_hover
        t_arrive = starts[nxt] - PRESS_T
        span = max(t_arrive - t_free, 1e-3)
        s = np.clip((t - t_free) / span, 0, 1)
        u = _smooth(last, target, s)
        # arc the hand up over the keys while travelling (more for longer moves)
        # so trailing fingers don't brush notes on the way
        iz, ix = (kin.names.index(f"{hand}_A_slide_{a}") for a in "zx")
        lift = min(TRAVEL_LIFT, 0.3 * abs(target[ix] - last[ix])
                   + 0.2 * np.abs(target - last)[kin.reg < 0.1].max())
        u[iz] = min(u[iz] + lift * np.sin(np.pi * s), kin.hi[iz])
        return u

    def run(self, video_path: str | None = None, camera: str = "player",
            fps: int = 30, width: int = 1280, height: int = 720,
            tail: float = 1.0):
        m = self.scene.model
        d = mujoco.MjData(m)
        reader = piano.KeyReader(m, self.scene.layout)
        acts = {h: self.kin[h].acts for h in self.scene.hands}
        # start every hand already *in* its rest hover pose (joints too, not
        # just the targets), so it doesn't flop onto the keys at t=0
        for h in self.scene.hands:
            u = self.control(h, 0.0)
            d.ctrl[acts[h]] = u
            for ui, entries in zip(u, self.kin[h].qmap):
                for adr, c in entries:
                    d.qpos[adr] = ui * c
        mujoco.mj_forward(m, d)
        end_t = self.beat_time(max(x.beat + x.length for x in self.hits)) + tail
        renderer = None
        frames = []
        if video_path:
            renderer = mujoco.Renderer(m, height, width)
            opt = mujoco.MjvOption()
            cam = scene_camera(camera)
        down_prev = reader.down(d)
        onsets, events = {}, []
        next_frame = 0.0
        while d.time < end_t:
            for h in self.scene.hands:
                d.ctrl[acts[h]] = self.control(h, d.time)
            mujoco.mj_step(m, d)
            down = reader.down(d)
            for i in np.flatnonzero(down & ~down_prev):
                vel = abs(d.qvel[m.jnt_dofadr[m.joint(f"keyj_{reader.midis[i]}").id]])
                onsets[reader.midis[i]] = (d.time, min(1.0, vel / 0.8))
            for i in np.flatnonzero(~down & down_prev):
                n = int(reader.midis[i])
                if n in onsets:
                    t0, v = onsets.pop(n)
                    events.append((n, t0, d.time, v))
            down_prev = down
            if renderer and d.time >= next_frame:
                renderer.update_scene(d, camera=cam, scene_option=opt)
                frames.append(renderer.render())
                next_frame += 1.0 / fps
        for n, (t0, v) in onsets.items():
            events.append((n, t0, d.time, v))
        events.sort(key=lambda e: e[1])
        if video_path:
            _write_av(video_path, frames, fps, events, d.time)
        return events

    def score(self, events, tol: float = 0.12) -> dict:
        """Compare what the physics played with what was asked for."""
        wanted = []
        for hit, plan in zip(self.hits, self.plans):
            for h, p in plan.items():
                if p is not None:
                    wanted += [(n, self.beat_time(hit.beat)) for n in p.notes]
        played = [(n, t0) for n, t0, _, _ in events]
        used = set()
        hits = 0
        for n, t in wanted:
            for j, (pn, pt) in enumerate(played):
                if j not in used and pn == n and abs(pt - t) < tol:
                    used.add(j)
                    hits += 1
                    break
        wrong = len(played) - len(used)
        return {"target_notes": len(wanted), "correct": hits, "extra": wrong,
                "precision": hits / max(1, len(played)),
                "recall": hits / max(1, len(wanted))}


def _write_av(path, frames, fps, events, duration):
    import imageio
    import imageio_ffmpeg
    silent = path + ".silent.mp4"
    wav = path + ".wav"
    imageio.mimwrite(silent, frames, fps=fps, codec="libx264", quality=8,
                     macro_block_size=1)
    audio.write_wav(wav, audio.render(events, duration))
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", silent, "-i", wav,
                    "-c:v", "copy", "-c:a", "aac", "-shortest", path], check=True)
    os.remove(silent)
    os.remove(wav)
