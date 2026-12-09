"""Unified embodied piano environment: ideation and execution in one loop.

No symbolic planner, no IK tracker, no fingering labels. One continuous
sensorimotor policy runs at 50 Hz in two seamlessly switchable modes that
share the exact same observation and action space:

  - mode="transcribe": a reference phrase plays into the `ref` channel; the
    hand repeats it until those physical gestures and touch patterns bake
    into its weights.
  - mode="discover":   the `ref` channel is masked to zero (`has_ref=0`);
    the hand improvises freely over the live backing band under the
    three-force DiscoveryScorer (Control + Musical Gravity + Boredom/Novelty),
    carrying the muscle-memory history of its transcriptions into free play.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

import mujoco
import numpy as np

from . import audio, music, piano, scene

try:
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYM = True
except ImportError:
    _HAS_GYM = False


DEFAULT_LO = 53   # F3
DEFAULT_HI = 84   # C6 (32 keys = 2.5+ octaves)
CONTROL_SUBSTEPS = 4   # 4 * 5ms = 20ms (50 Hz control)


@dataclass
class EpisodeMetrics:
    mode: str
    groove: str
    transcription: str | None
    key_shift: int
    total_reward: float
    n_onsets: int
    unique_pitches: int
    mean_velocity: float
    chords_played: int
    resolutions: int
    novel_motifs: int
    out_of_scale_frac: float
    clipped_action_frac: float
    finger_dist: list[float]     # usage share [th, ff, mf, rf, lf]
    mean_effort: float


class EmbodiedJazzEnv:
    """Gymnasium-compatible unified embodied jazz piano environment."""

    def __init__(
        self,
        hand: str = "right",
        lo: int = DEFAULT_LO,
        hi: int = DEFAULT_HI,
        groove: str = "ii_v_i_c",
        transcription: str | None = "evans_comp",
        mode: str = "discover",
        keys: tuple[int, ...] | list[int] = (0,),
        episode_beats: float = 16.0,
        pyramidal: bool = True,
        egocentric_obs: bool = False,
        scorer: music.DiscoveryScorer | None = None,
        seed: int = 0,
    ):
        assert mode in ("transcribe", "discover")
        self.side = hand
        self.hand = "rh" if hand == "right" else "lh"
        self.lo, self.hi = lo, hi
        self.mode = mode
        self.egocentric_obs = egocentric_obs
        self.keys = tuple(int(k) % 12 for k in keys) or (0,)
        self.key_shift = self.keys[0]
        self.episode_beats = episode_beats
        self.base_groove = music.GROOVES[groove]
        self.base_transcription = (music.TRANSCRIPTIONS[transcription]
                                   if transcription is not None else None)
        self.groove = self.base_groove.transposed(self.key_shift)
        self.transcription = (
            self.base_transcription.transposed(self.key_shift, lo, hi)
            if self.base_transcription is not None else None
        )
        self.scorer = scorer if scorer is not None else music.DiscoveryScorer()
        self.rng = np.random.default_rng(seed)

        self.scene = scene.build(
            hands=(hand,), lo=lo, hi=hi,
            home={hand: 0.08 if hand == "right" else -0.22},
            forearm_roll=True, pyramidal=pyramidal,
        )
        self.m = self.scene.model
        self.d = mujoco.MjData(self.m)
        self.dt = self.m.opt.timestep * CONTROL_SUBSTEPS

        self.reader = piano.KeyReader(self.m, self.scene.layout)
        self.tracker = piano.KeyTracker(self.reader)
        self.tactile = scene.TactileReader(self.scene, self.hand)

        self.acts = self.scene.hand_actuators(self.hand)
        self.act_names = [self.m.actuator(a).name for a in self.acts]
        self.lo_ctrl = self.m.actuator_ctrlrange[self.acts, 0].copy()
        self.hi_ctrl = self.m.actuator_ctrlrange[self.acts, 1].copy()
        # Keep the carriage strictly over the active keyboard slice so the hand
        # can never drift off the ends of the piano into a zero-effort dead zone.
        home_x = self.scene.home_x[self.hand]
        x_min = self.scene.layout[0].x - home_x + 0.02
        x_max = self.scene.layout[-1].x - home_x - 0.02
        for i, n in enumerate(self.act_names):
            if n.endswith("slide_x"):
                self.lo_ctrl[i] = max(self.lo_ctrl[i], x_min)
                self.hi_ctrl[i] = min(self.hi_ctrl[i], x_max)
            elif n.endswith("slide_z"):
                self.lo_ctrl[i] = max(self.lo_ctrl[i], -0.015)
                self.hi_ctrl[i] = min(self.hi_ctrl[i], 0.048)
        self.frange = np.maximum(1.0, np.abs(self.m.actuator_forcerange[self.acts, 1]))
        self.n_act = len(self.acts)
        self.n_keys = len(self.reader.midis)

        # Hand joint addresses for proprioception
        self.hand_qadr = []
        self.hand_vadr = []
        for j in range(self.m.njnt):
            name = self.m.joint(j).name
            if name.startswith(self.hand + "_"):
                self.hand_qadr.append(self.m.jnt_qposadr[j])
                self.hand_vadr.append(self.m.jnt_dofadr[j])
        self.hand_qadr = np.array(self.hand_qadr)
        self.hand_vadr = np.array(self.hand_vadr)
        self.slide_x_vadr = int(self.m.jnt_dofadr[self.m.joint(f"{self.hand}_slide_x").id])

        self.tip_sites = [self.scene.tip_site(self.hand, f) for f in scene.FINGERS]
        self.key_pos = np.array([k.press_point for k in self.scene.layout], dtype=np.float64)

        # EMA-smoothed target control (alpha=0.20 at 50 Hz -> ~100 ms time constant)
        # with piecewise asymmetric mapping around u_neutral so every actuator
        # reaches 100% of [lo_ctrl, hi_ctrl] with zero dead zones.
        self.ctrl_alpha = 0.20
        self.u_neutral = self._neutral_pose()
        self.span_pos = np.maximum(1e-4, self.hi_ctrl - self.u_neutral)
        self.span_neg = np.maximum(1e-4, self.u_neutral - self.lo_ctrl)
        self.ctrl_mid = 0.5 * (self.lo_ctrl + self.hi_ctrl)
        self.ctrl_half = 0.5 * (self.hi_ctrl - self.lo_ctrl)
        self.u_cur = self.u_neutral.copy()
        self.prev_action = np.zeros(self.n_act + 1, dtype=np.float64)
        self.pedal = 0.0
        self.t = 0.0
        self.beat = 0.0
        self._efforts: list[float] = []
        self._velocities: list[float] = []
        self._pitches: set[int] = set()
        self._clipped_fracs: list[float] = []
        self._consumed_notes: set[tuple[int, int]] = set()
        self._ep_onsets_beats: list[tuple[float, float, int, float]] = []
        self._last_amp_n: int = 0
        self._ep_reward = 0.0

        # Compute observation & action dimensions
        sample_obs = self._obs()
        self.obs_dim = int(sample_obs.shape[0])
        self.act_dim = self.n_act + 1   # hand actuators + sustain pedal
        if _HAS_GYM:
            self.observation_space = spaces.Box(
                -np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32)
            self.action_space = spaces.Box(
                -1.0, 1.0, shape=(self.act_dim,), dtype=np.float32)

    def _neutral_pose(self) -> np.ndarray:
        """Relaxed curved hand hovering just above the middle of its range."""
        u = np.zeros(self.n_act, dtype=np.float64)
        for i, n in enumerate(self.act_names):
            if n.endswith("slide_z"):
                u[i] = 0.034
            elif n.endswith("J3"):
                u[i] = 0.55
            elif n.endswith("J0"):
                u[i] = 0.90
            elif n.endswith("THJ4"):
                u[i] = 0.60
            elif n.endswith("THJ5"):
                u[i] = 0.30 if self.hand == "rh" else -0.30
        # Keep neutral pose at least 5% inside [lo, hi] so every actuator has
        # both positive and negative headroom (zero dead zones on THJ3/LFJ5).
        margin = 0.05 * (self.hi_ctrl - self.lo_ctrl)
        return np.clip(u, self.lo_ctrl + margin, self.hi_ctrl - margin)

    def set_mode(self, mode: str, groove: str | None = None,
                 transcription: str | None = None,
                 keys: tuple[int, ...] | list[int] | None = None) -> None:
        assert mode in ("transcribe", "discover")
        self.mode = mode
        if groove is not None:
            self.base_groove = music.GROOVES[groove]
        if transcription is not None:
            self.base_transcription = music.TRANSCRIPTIONS[transcription]
        elif mode == "discover":
            self.base_transcription = None
        if keys is not None:
            self.keys = tuple(int(k) % 12 for k in keys) or (0,)
        self._apply_key(self.keys[0])

    def _apply_key(self, shift: int) -> None:
        self.key_shift = int(shift) % 12
        self.groove = self.base_groove.transposed(self.key_shift)
        self.transcription = (
            self.base_transcription.transposed(self.key_shift, self.lo, self.hi)
            if self.base_transcription is not None else None
        )

    def action_to_target(self, a_hand: np.ndarray) -> np.ndarray:
        """Piecewise map a_hand in [-1, 1] around u_neutral -> [lo_ctrl, hi_ctrl]."""
        a_h = np.clip(a_hand, -1.0, 1.0)
        return np.clip(
            self.u_neutral + np.where(a_h >= 0.0, a_h * self.span_pos, a_h * self.span_neg),
            self.lo_ctrl, self.hi_ctrl,
        )

    def target_to_action(self, u_target: np.ndarray) -> np.ndarray:
        """Exact inverse of action_to_target for BC demonstration collection."""
        du = np.clip(u_target, self.lo_ctrl, self.hi_ctrl) - self.u_neutral
        return np.clip(
            np.where(du >= 0.0, du / self.span_pos, du / self.span_neg),
            -1.0, 1.0,
        )

    def reset(self, *, seed: int | None = None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if len(self.keys) > 1:
            self._apply_key(int(self.rng.choice(self.keys)))
        else:
            self._apply_key(self.keys[0])
        mujoco.mj_resetData(self.m, self.d)
        self.tracker.reset()
        self.scorer.reset_episode()

        # Small random starting jitter so the hand learns from varied postures
        u0 = self.u_neutral.copy()
        jitter = self.rng.normal(0.0, 0.08, size=self.n_act) * self.ctrl_half
        u0 = np.clip(u0 + jitter, self.lo_ctrl, self.hi_ctrl)
        self.u_cur = u0
        self.d.ctrl[self.acts] = u0
        # Place carriage near neutral immediately
        for i, n in enumerate(self.act_names):
            if "slide_" in n or n.endswith("_roll"):
                jname = n.replace("_A_", "_")
                jid = self.m.joint(jname).id
                self.d.qpos[self.m.jnt_qposadr[jid]] = u0[i]
        mujoco.mj_forward(self.m, self.d)

        self.pedal = 0.0
        self.t = 0.0
        self.beat = 0.0
        self.prev_action[:] = 0.0
        self._efforts.clear()
        self._velocities.clear()
        self._pitches.clear()
        self._clipped_fracs.clear()
        self._consumed_notes.clear()
        self._ep_onsets_beats.clear()
        self._last_amp_n = 0
        self._ep_reward = 0.0
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        # 1. Proprioception
        qpos = self.d.qpos[self.hand_qadr].astype(np.float32)
        qvel = np.clip(self.d.qvel[self.hand_vadr] / 5.0, -3.0, 3.0).astype(np.float32)
        u_norm = ((self.u_cur - self.lo_ctrl) /
                  np.maximum(1e-4, self.hi_ctrl - self.lo_ctrl) * 2.0 - 1.0).astype(np.float32)
        # 2. Tactile (5 fingers x 3)
        tac = self.tactile.read(self.d).ravel()
        # 3. Own instrument (key depths + currently sounding envelopes)
        depths = self.reader.depth(self.d).astype(np.float32)
        sounding = self.tracker.sounding.astype(np.float32)
        # 4. Backing band ears (30 floats)
        band = self.groove.obs_features(self.beat)
        # 5. Reference transcription channel (zeroed in discover mode!)
        if self.mode == "transcribe" and self.transcription is not None:
            active, upcoming = self.transcription.target_roll(
                self.beat, self.reader.midis, lookahead_beats=1.0)
            has_ref = np.array([1.0], dtype=np.float32)
        else:
            active = np.zeros(self.n_keys, dtype=np.float32)
            upcoming = np.zeros(self.n_keys, dtype=np.float32)
            has_ref = np.array([0.0], dtype=np.float32)

        parts = [
            qpos, qvel, u_norm, np.array([self.pedal], dtype=np.float32),
            tac, depths, sounding, band,
        ]
        if self.egocentric_obs:
            # 3D fingertip positions + vector from each fingertip to its nearest key
            # (5*3 + 5*3 = 30 floats) + 32-key harmony projection (chord + scale = 64 floats)
            tips = np.array([self.d.site_xpos[s] for s in self.tip_sites], dtype=np.float32)
            diff = self.key_pos[None, :, :].astype(np.float32) - tips[:, None, :]
            nearest_idx = np.argmin(np.sum(diff ** 2, axis=-1), axis=-1)
            nearest_vec = diff[np.arange(len(self.tip_sites)), nearest_idx]
            pcs = self.reader.midis % 12
            key_chord = band[:12][pcs]
            key_scale = band[12:24][pcs]
            parts.extend([tips.ravel(), (nearest_vec * 10.0).ravel(),
                          key_chord, key_scale])
        parts.extend([has_ref, active, upcoming])
        return np.concatenate(parts)

    def harmony_mask_indices(self) -> np.ndarray:
        """Indices in obs corresponding to harmonic context (excluding beat phase),
        used for Classifier-Free Guidance (CFG) harmony dropout."""
        # band starts right after qpos + qvel + u_norm + pedal + tac + depths + sounding
        offset = (len(self.hand_qadr) + len(self.hand_vadr) + self.n_act + 1
                  + 15 + self.n_keys + self.n_keys)
        idx = list(range(offset, offset + 24))   # chord_mask (12) + scale_mask (12)
        if self.egocentric_obs:
            # After band(30) + tips(15) + nearest_vec(15) -> key_chord(n_keys) + key_scale(n_keys)
            k_off = offset + 30 + 30
            idx.extend(range(k_off, k_off + 2 * self.n_keys))
        return np.array(idx, dtype=np.int64)

    def _transcribe_reward(self, onsets: list[tuple[int, float]],
                           effort: float) -> float:
        assert self.transcription is not None
        active, upcoming = self.transcription.target_roll(
            self.beat, self.reader.midis, lookahead_beats=0.8)
        depths = self.reader.depth(self.d)
        target_mask = active > 0.01
        r = -0.05 * effort

        # Dense key-depth tracking: push target keys down, keep non-targets up
        wrong_depth = depths[~target_mask]
        if np.any(target_mask):
            r += 0.70 * float(np.mean(depths[target_mask]))
            # Clean-voicing bonus: all target keys down AND zero wrong keys sounding
            all_targets_down = bool(np.all(depths[target_mask] > piano.PRESS_FRACTION))
            no_wrong_down = not bool(np.any(wrong_depth > piano.PRESS_FRACTION))
            if all_targets_down and no_wrong_down:
                r += 0.35
        if len(wrong_depth):
            r -= 0.20 * float(np.sum(np.clip(wrong_depth - 0.10, 0.0, 1.0)))

        # Once-per-note onset matching (no double-dipping on early/re-struck notes)
        tr = self.transcription
        L = tr.length_beats
        cur_loop = int(self.beat // L)
        for midi, vel in onsets:
            matched = None
            best_dt = 999.0
            for loop_i in (cur_loop - 1, cur_loop, cur_loop + 1):
                if loop_i < 0:
                    continue
                for ni, ev in enumerate(tr.notes):
                    if ev.midi != midi or (loop_i, ni) in self._consumed_notes:
                        continue
                    sched_b = loop_i * L + ev.beat
                    dt_b = self.beat - sched_b
                    if -0.18 <= dt_b <= 0.28 and abs(dt_b) < best_dt:
                        best_dt = abs(dt_b)
                        matched = (loop_i, ni, ev.vel)
            if matched is not None:
                loop_i, ni, target_v = matched
                self._consumed_notes.add((loop_i, ni))
                v_bonus = 1.0 - abs(vel - target_v)
                r += 1.5 + 0.5 * float(v_bonus)
            else:
                r -= 0.60

        # Gentle proximity shaping toward active/imminent keys so transcription
        # learns without any IK teacher or fingering labels
        want_idx = np.flatnonzero((active > 0.01) | (upcoming > 0.4))
        if len(want_idx):
            tips = np.array([self.d.site_xpos[s] for s in self.tip_sites])
            dists = np.linalg.norm(
                tips[:, None, :] - self.key_pos[None, want_idx, :], axis=-1)
            min_d = np.min(dists, axis=0)   # closest finger to each wanted key
            r += 0.18 * float(np.mean(np.exp(-min_d / 0.045)))

        return float(r)

    def step(self, action: np.ndarray):
        raw_a = np.asarray(action, dtype=np.float64)
        self._clipped_fracs.append(float(np.mean(np.abs(raw_a) > 1.0)))
        a = np.clip(raw_a, -1.0, 1.0)
        u_target = self.action_to_target(a[:self.n_act])
        self.u_cur = self.u_cur + self.ctrl_alpha * (u_target - self.u_cur)
        self.pedal = float(0.5 * (a[-1] + 1.0))
        self.d.ctrl[self.acts] = self.u_cur

        onsets: list[tuple[int, float]] = []
        active_fingers_set: set[int] = set()
        sub_dt = self.m.opt.timestep
        for _ in range(CONTROL_SUBSTEPS):
            mujoco.mj_step(self.m, self.d)
            self.t += sub_dt
            sub_on = self.tracker.step(self.d, self.t, sub_dt, self.pedal)
            if sub_on:
                onsets.extend(sub_on)
                tac_sub = self.tactile.read(self.d)
                for fi in range(5):
                    if tac_sub[fi, 2] > 0.015 or tac_sub[fi, 0] > 0.5 or tac_sub[fi, 1] > 0.5:
                        active_fingers_set.add(fi)

        spb = 60.0 / self.groove.bpm
        dt_beats = self.dt / spb
        self.beat = self.t / spb

        effort = float(np.mean(np.abs(self.d.actuator_force[self.acts]) / self.frange))
        arm_speed = float(abs(self.d.qvel[self.slide_x_vadr]))
        self._efforts.append(effort)
        for m, v in onsets:
            self._pitches.add(m)
            self._velocities.append(v)
            self._ep_onsets_beats.append((self.beat, 0.35, m, v))

        if self.mode == "transcribe" and self.transcription is not None:
            reward = self._transcribe_reward(onsets, effort)
        else:
            n_down = int(np.sum(self.tracker.is_down))
            has_contact = bool(self.tactile.read(self.d)[:, 2].max() > 0.01)
            reward = self.scorer.step(
                onsets, n_down, effort, self.groove, self.beat, dt_beats,
                has_contact=has_contact, arm_speed=arm_speed,
                active_fingers=tuple(sorted(active_fingers_set)))

        # Penalise high-frequency action jitter/shaking so gestures stay fluid
        jerk = float(np.mean((a - self.prev_action) ** 2))
        reward -= 0.08 * jerk
        self.prev_action = a.copy()

        self._ep_reward += reward
        truncated = self.beat >= self.episode_beats
        terminated = False
        info: dict = {}
        # Dense sliding-window AMP export every 4 new onsets (once >= 8 notes)
        if (self.mode == "discover"
                and len(self._ep_onsets_beats) >= 8
                and len(self._ep_onsets_beats) - self._last_amp_n >= 4):
            self._last_amp_n = len(self._ep_onsets_beats)
            info["amp_window"] = list(self._ep_onsets_beats[-16:])

        if truncated:
            info["metrics"] = self.metrics()
            raw_ev = self.tracker.flush(self.t)
            info["events"] = [
                (t0 / spb, max(0.05, (t1 - t0) / spb), m, v)
                for m, t0, t1, v in raw_ev
            ]
        return self._obs(), float(reward), terminated, truncated, info

    def metrics(self) -> EpisodeMetrics:
        oos_frac = (self.scorer.out_of_scale_count / self.scorer.onset_count
                    if self.scorer.onset_count > 0 else 0.0)
        fc = self.scorer.finger_counts
        ftot = sum(fc)
        fdist = [round(c / ftot, 2) for c in fc] if ftot > 0 else [0.0] * 5
        return EpisodeMetrics(
            mode=self.mode,
            groove=self.groove.name,
            transcription=(self.transcription.name
                           if self.mode == "transcribe" and self.transcription
                           else None),
            key_shift=self.key_shift,
            total_reward=round(self._ep_reward, 3),
            n_onsets=len(self._velocities),
            unique_pitches=len(self._pitches),
            mean_velocity=round(float(np.mean(self._velocities))
                                if self._velocities else 0.0, 3),
            chords_played=self.scorer.chords_played,
            resolutions=self.scorer.resolutions,
            novel_motifs=self.scorer.novel_motifs,
            out_of_scale_frac=round(float(oos_frac), 3),
            clipped_action_frac=round(float(np.mean(self._clipped_fracs))
                                      if self._clipped_fracs else 0.0, 3),
            finger_dist=fdist,
            mean_effort=round(float(np.mean(self._efforts))
                              if self._efforts else 0.0, 3),
        )


def render_audition(
    env: EmbodiedJazzEnv,
    policy_fn,
    out_mp4: str,
    camera: str = "hands",
    fps: int = 30,
    width: int = 960,
    height: int = 540,
    seed: int = 0,
) -> EpisodeMetrics:
    """Roll out one audition episode, mix piano + backing band audio, render MP4."""
    import imageio.v2 as imageio

    obs, _ = env.reset(seed=seed)
    renderer = mujoco.Renderer(env.m, height=height, width=width)
    cam = scene.camera(camera)
    frames = []
    next_frame_t = 0.0
    frame_dt = 1.0 / fps

    done = False
    while not done:
        if env.t >= next_frame_t - 1e-6:
            renderer.update_scene(env.d, camera=cam)
            frames.append(renderer.render())
            next_frame_t += frame_dt
        action = policy_fn(obs)
        obs, _, term, trunc, _ = env.step(action)
        done = term or trunc
    renderer.close()

    events = env.tracker.flush(env.t)
    duration = env.t
    piano_wav = audio.render(events, duration)
    band_wav = env.groove.render_backing(duration)
    n = min(len(piano_wav), len(band_wav))
    mix = np.tanh(1.1 * (0.78 * piano_wav[:n] + 0.55 * band_wav[:n])) * 0.85

    os.makedirs(os.path.dirname(out_mp4) or ".", exist_ok=True)
    tmp_vid = out_mp4 + ".vid.mp4"
    tmp_wav = out_mp4 + ".wav"
    imageio.mimsave(tmp_vid, frames, fps=fps, macro_block_size=1)
    audio.write_wav(tmp_wav, mix)

    res = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-i", tmp_vid, "-i", tmp_wav,
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4],
        check=False,
    )
    if res.returncode == 0:
        os.remove(tmp_vid)
        os.remove(tmp_wav)
    else:
        os.replace(tmp_vid, out_mp4)
    return env.metrics()
