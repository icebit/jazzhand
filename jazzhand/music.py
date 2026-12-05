"""Musical world for the embodied jazz hand: grooves, transcriptions, and discovery.

No symbolic planner lives here. This module only supplies:
  1. Backing tracks (Groove): bass + swing ride pulse + live harmonic context
     that the hand listens to.
  2. Transcriptions: short expressive phrases (beat, dur, midi, vel) the hand
     can shed by repetition so those physical gestures bake into its weights.
  3. DiscoveryScorer: the three-force reward (Physical Control + Musical
     Gravity + Boredom/Novelty) used during free improvisation when no
     reference transcription is active.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from . import audio

SWING_RATIO = 0.64   # swung 8th upbeat position within a beat


@dataclass(frozen=True)
class ChordSpan:
    name: str
    beats: float
    root_pc: int                  # 0=C .. 11=B
    chord_pcs: tuple[int, ...]    # core chord tones + sweet extensions
    scale_pcs: tuple[int, ...]    # parent scale pitch classes
    bass_line: tuple[int, ...]    # 1 MIDI bass note per beat


@dataclass
class Groove:
    """A looping backing track the hand plays over."""
    name: str
    bpm: float
    chords: list[ChordSpan]
    key_shift: int = 0   # semitones transposed from base key (0=C, 5=F, 10=Bb, 7=G)

    def transposed(self, semitones: int) -> "Groove":
        """Return a new Groove transposed by `semitones` (bass kept in 34..49)."""
        s = semitones % 12
        if s == 0:
            return self
        # Prefer nearest shift (-5..+6) so bass stays in natural upright range
        signed = s - 12 if s > 6 else s
        new_chords = []
        for c in self.chords:
            bass = []
            for b in c.bass_line:
                nb = b + signed
                while nb < 34:
                    nb += 12
                while nb > 49:
                    nb -= 12
                bass.append(nb)
            new_chords.append(ChordSpan(
                name=f"{c.name}+{s}",
                beats=c.beats,
                root_pc=(c.root_pc + s) % 12,
                chord_pcs=tuple((p + s) % 12 for p in c.chord_pcs),
                scale_pcs=tuple((p + s) % 12 for p in c.scale_pcs),
                bass_line=tuple(bass),
            ))
        return Groove(f"{self.name}_k{s}", self.bpm, new_chords, key_shift=s)

    @property
    def total_beats(self) -> float:
        return sum(c.beats for c in self.chords)

    def chord_at(self, beat: float) -> tuple[ChordSpan, float]:
        b = beat % self.total_beats
        acc = 0.0
        for c in self.chords:
            if b < acc + c.beats:
                return c, b - acc
            acc += c.beats
        return self.chords[0], 0.0

    def obs_features(self, beat: float) -> np.ndarray:
        """Compact real-time 'ears' vector for the backing band (30 floats):
          - 12-dim chord-tone mask (pitch classes)
          - 12-dim scale-tone mask (pitch classes)
          - 6-dim rhythmic phase: sin/cos of beat, 2-beat, 4-beat bar
        """
        c, _ = self.chord_at(beat)
        chord_m = np.zeros(12, dtype=np.float32)
        scale_m = np.zeros(12, dtype=np.float32)
        for pc in c.chord_pcs:
            chord_m[pc % 12] = 1.0
        for pc in c.scale_pcs:
            scale_m[pc % 12] = 1.0
        phase = np.array([
            np.sin(2 * np.pi * beat),
            np.cos(2 * np.pi * beat),
            np.sin(2 * np.pi * beat / 2.0),
            np.cos(2 * np.pi * beat / 2.0),
            np.sin(2 * np.pi * beat / 4.0),
            np.cos(2 * np.pi * beat / 4.0),
        ], dtype=np.float32)
        return np.concatenate([chord_m, scale_m, phase])

    def render_backing(self, duration: float, sr: int = audio.SR) -> np.ndarray:
        """Synthesize a warm walking upright bass + soft swing ride cymbal."""
        n_total = int((duration + 2.0) * sr)
        out = np.zeros(n_total, dtype=np.float64)
        spb = 60.0 / self.bpm
        n_beats = int(duration / spb) + 1
        rng = np.random.default_rng(42)

        for bi in range(n_beats):
            t_on = bi * spb
            if t_on >= duration:
                break
            c, local_b = self.chord_at(float(bi))
            bass_midi = c.bass_line[int(local_b) % len(c.bass_line)]
            # Plucked upright bass
            f = audio.midi_hz(bass_midi)
            dur = spb * 0.92
            n = int((dur + 0.12) * sr)
            t = np.arange(n) / sr
            tone = (np.sin(2 * np.pi * f * t)
                    + 0.45 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-5 * t)
                    + 0.18 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-10 * t))
            env = np.exp(-2.8 * t) * np.minimum(1.0, t / 0.008)
            env *= np.clip(1.0 - (t - dur) / 0.08, 0.0, 1.0)
            s = int(t_on * sr)
            out[s:s + n] += 0.22 * tone * env[:len(out) - s]

            # Swing ride cymbal: ting - ting-a - ting - ting-a
            ride_hits = [(0.0, 0.09 if bi % 2 == 0 else 0.12)]
            if bi % 2 == 1:
                ride_hits.append((SWING_RATIO * spb, 0.07))
            for off, amp in ride_hits:
                rs = int((t_on + off) * sr)
                if rs >= n_total:
                    continue
                rn = min(int(0.14 * sr), n_total - rs)
                rt = np.arange(rn) / sr
                # Metallic shimmer = high-passed noise + inharmonic partials
                noise = rng.standard_normal(rn)
                noise = np.diff(noise, prepend=0.0)
                shimmer = (0.5 * noise
                           + 0.25 * np.sin(2 * np.pi * 3420 * rt)
                           + 0.25 * np.sin(2 * np.pi * 5180 * rt))
                renv = np.exp(-26.0 * rt) * np.minimum(1.0, rt / 0.002)
                out[rs:rs + rn] += amp * shimmer * renv

        return out


# Starter grooves (chord_pcs = strict 1/3/5/7 chord tones; extensions live in scale_pcs)
GROOVES: dict[str, Groove] = {
    "ii_v_i_c": Groove(
        name="ii_v_i_c",
        bpm=96.0,
        chords=[
            ChordSpan("Dm9",   4.0, 2, (2, 5, 9, 0),  (2, 4, 5, 7, 9, 11, 0), (38, 41, 45, 43)),
            ChordSpan("G13",   4.0, 7, (7, 11, 2, 5), (7, 9, 11, 0, 2, 4, 5), (43, 47, 50, 41)),
            ChordSpan("Cmaj9", 4.0, 0, (0, 4, 7, 11), (0, 2, 4, 5, 7, 9, 11), (36, 40, 43, 47)),
            ChordSpan("A7b13", 4.0, 9, (9, 1, 4, 7),  (9, 10, 1, 2, 4, 5, 7), (45, 43, 41, 40)),
        ],
    ),
    "dorian_dm": Groove(
        name="dorian_dm",
        bpm=104.0,
        chords=[
            ChordSpan("Dm9", 8.0, 2, (2, 5, 9, 0), (2, 4, 5, 7, 9, 11, 0),
                      (38, 45, 41, 43, 38, 40, 41, 45)),
        ],
    ),
}


@dataclass(frozen=True)
class NoteEvent:
    beat: float
    dur: float
    midi: int
    vel: float = 0.7


@dataclass
class Transcription:
    """A short expressive phrase the hand can shed by repetition."""
    name: str
    groove: str
    length_beats: float
    notes: list[NoteEvent]

    def transposed(self, semitones: int, lo: int = 53, hi: int = 84) -> "Transcription":
        """Transpose phrase by semitones, wrapping octaves to stay in [lo, hi]."""
        s = semitones % 12
        if s == 0:
            return self
        signed = s - 12 if s > 6 else s
        new_notes = []
        for ev in self.notes:
            m = ev.midi + signed
            while m < lo:
                m += 12
            while m > hi:
                m -= 12
            new_notes.append(NoteEvent(ev.beat, ev.dur, m, ev.vel))
        return Transcription(f"{self.name}_k{s}", self.groove, self.length_beats, new_notes)

    def target_roll(self, beat: float, midis: np.ndarray,
                    lookahead_beats: float = 1.0,
                    onset_window: float = 0.18) -> tuple[np.ndarray, np.ndarray]:
        """Returns two arrays of length len(midis):
          - active_vel: target key velocity if the note should be held right now
          - upcoming:   [0..1] urgency ramp for notes arriving within lookahead_beats
        """
        b = beat % self.length_beats
        active = np.zeros(len(midis), dtype=np.float32)
        upcoming = np.zeros(len(midis), dtype=np.float32)
        idx_map = {int(m): i for i, m in enumerate(midis)}
        for ev in self.notes:
            idx = idx_map.get(ev.midi)
            if idx is None:
                continue
            # Distance ahead on the loop
            dt = (ev.beat - b) % self.length_beats
            # Currently held?
            since = (b - ev.beat) % self.length_beats
            if 0.0 <= since < ev.dur:
                active[idx] = max(active[idx], ev.vel)
            # Arriving soon?
            if 0.0 <= dt <= lookahead_beats:
                upcoming[idx] = max(upcoming[idx], float(1.0 - dt / lookahead_beats))
            elif self.length_beats - dt < onset_window:
                upcoming[idx] = 1.0
        return active, upcoming


# Starter transcriptions (all fit naturally within the Shadow Hand's ~7th span!)
TRANSCRIPTIONS: dict[str, Transcription] = {
    "evans_comp": Transcription(
        name="evans_comp",
        groove="ii_v_i_c",
        length_beats=16.0,
        notes=[
            # Bar 1: Dm9 rootless (F A C E) Charleston
            NoteEvent(0.0,  1.2, 65, 0.72), NoteEvent(0.0,  1.2, 69, 0.65),
            NoteEvent(0.0,  1.2, 72, 0.68), NoteEvent(0.0,  1.2, 76, 0.80),
            NoteEvent(1.64, 0.6, 65, 0.55), NoteEvent(1.64, 0.6, 69, 0.52),
            NoteEvent(1.64, 0.6, 72, 0.55), NoteEvent(1.64, 0.6, 76, 0.65),
            # Bar 2: G13 (F A B E)
            NoteEvent(4.0,  1.2, 65, 0.70), NoteEvent(4.0,  1.2, 69, 0.64),
            NoteEvent(4.0,  1.2, 71, 0.68), NoteEvent(4.0,  1.2, 76, 0.82),
            NoteEvent(5.64, 0.7, 65, 0.55), NoteEvent(5.64, 0.7, 69, 0.52),
            NoteEvent(5.64, 0.7, 71, 0.55), NoteEvent(5.64, 0.7, 76, 0.65),
            # Bar 3: Cmaj9 (E G B D)
            NoteEvent(8.0,  1.5, 64, 0.70), NoteEvent(8.0,  1.5, 67, 0.65),
            NoteEvent(8.0,  1.5, 71, 0.68), NoteEvent(8.0,  1.5, 74, 0.80),
            NoteEvent(10.64, 0.6, 64, 0.50), NoteEvent(10.64, 0.6, 67, 0.48),
            NoteEvent(10.64, 0.6, 71, 0.52), NoteEvent(10.64, 0.6, 74, 0.62),
            # Bar 4: A7b13 (C# F G Bb)
            NoteEvent(12.0, 1.2, 61, 0.68), NoteEvent(12.0, 1.2, 65, 0.64),
            NoteEvent(12.0, 1.2, 67, 0.66), NoteEvent(12.0, 1.2, 70, 0.78),
        ],
    ),
    "guide_line": Transcription(
        name="guide_line",
        groove="ii_v_i_c",
        length_beats=16.0,
        notes=[
            # Swinging single-note ii-V-I line with chromatic enclosure
            NoteEvent(0.0,  0.55, 69, 0.70),  # A4
            NoteEvent(0.64, 0.35, 72, 0.62),  # C5
            NoteEvent(1.0,  0.55, 76, 0.82),  # E5
            NoteEvent(1.64, 0.35, 74, 0.65),  # D5
            NoteEvent(2.0,  0.80, 72, 0.74),  # C5
            NoteEvent(3.64, 0.35, 71, 0.68),  # B4 -> leads into G13
            NoteEvent(4.0,  0.55, 69, 0.75),  # A4
            NoteEvent(4.64, 0.35, 68, 0.58),  # Ab4 (chromatic)
            NoteEvent(5.0,  0.55, 67, 0.72),  # G4
            NoteEvent(5.64, 0.35, 65, 0.68),  # F4
            NoteEvent(6.0,  0.90, 64, 0.78),  # E4 (anticipated)
            NoteEvent(8.0,  1.20, 67, 0.75),  # G4
            NoteEvent(9.64, 0.35, 71, 0.68),  # B4
            NoteEvent(10.0, 0.90, 74, 0.80),  # D5
            NoteEvent(12.0, 0.55, 73, 0.74),  # C#5 (on A7b13)
            NoteEvent(12.64, 0.35, 70, 0.66), # Bb4
            NoteEvent(13.0, 0.80, 69, 0.76),  # A4
        ],
    ),
    "dorian_motif": Transcription(
        name="dorian_motif",
        groove="dorian_dm",
        length_beats=8.0,
        notes=[
            NoteEvent(0.0,  0.55, 65, 0.72),  # F4
            NoteEvent(0.64, 0.35, 67, 0.60),  # G4
            NoteEvent(1.0,  0.55, 69, 0.78),  # A4
            NoteEvent(1.64, 0.35, 72, 0.68),  # C5
            NoteEvent(2.0,  1.10, 74, 0.82),  # D5
            NoteEvent(4.0,  0.55, 72, 0.72),  # C5
            NoteEvent(4.64, 0.35, 69, 0.64),  # A4
            NoteEvent(5.0,  1.20, 65, 0.70),  # F4 + A4 dyad
            NoteEvent(5.0,  1.20, 69, 0.74),
        ],
    ),
    "shell_stabs": Transcription(
        name="shell_stabs",
        groove="ii_v_i_c",
        length_beats=16.0,
        notes=[
            # Crisp 2- and 3-note comping stabs across the middle register
            NoteEvent(0.0,  0.7, 65, 0.70), NoteEvent(0.0,  0.7, 72, 0.75),  # Dm9 F-C
            NoteEvent(2.64, 0.5, 65, 0.60), NoteEvent(2.64, 0.5, 69, 0.62),  # F-A
            NoteEvent(4.0,  0.8, 65, 0.72), NoteEvent(4.0,  0.8, 71, 0.78),  # G13 F-B
            NoteEvent(6.64, 0.5, 69, 0.65), NoteEvent(6.64, 0.5, 76, 0.75),  # A-E
            NoteEvent(8.0,  1.1, 64, 0.70), NoteEvent(8.0,  1.1, 71, 0.76),  # Cmaj9 E-B
            NoteEvent(10.64, 0.5, 67, 0.62), NoteEvent(10.64, 0.5, 74, 0.72), # G-D
            NoteEvent(12.0, 0.8, 61, 0.70), NoteEvent(12.0, 0.8, 67, 0.74),  # A7 C#-G
            NoteEvent(14.64, 0.5, 65, 0.62), NoteEvent(14.64, 0.5, 70, 0.70), # F-Bb
        ],
    ),
}


@dataclass
class DiscoveryScorer:
    """Three-force intrinsic reward for open-ended musical discovery:
      1. Physical Control   (clean intentional strikes, low effort, no mashing)
      2. Musical Gravity    (strict 1/3/5/7 chord tones + melodic contour +
                             multi-finger voicings + tension->resolution + pocket)
      3. Rolling Novelty    (gated on positive musical base score, keyed on
                             scale-degree + contour over a 25-episode window)
    """
    recent_ep_motifs: deque = field(default_factory=lambda: deque(maxlen=25))
    w_control: float = 0.18
    w_harmony: float = 0.65
    w_contour: float = 0.28
    w_voicing: float = 0.30
    w_pocket: float = 0.25
    w_novelty: float = 0.35

    def reset_episode(self) -> None:
        if hasattr(self, "ep_motifs") and self.ep_motifs:
            self.recent_ep_motifs.append(self.ep_motifs)
        self.pending_tension: list[tuple[int, float]] = []  # (midi, beat)
        self.recent_notes: deque[tuple[int, float]] = deque(maxlen=16)
        self.recent_sets: deque[frozenset[int]] = deque(maxlen=2)
        self.event_beats: deque[float] = deque()            # 1 entry per rhythmic event
        self.last_key_beat: dict[int, float] = {}
        self.last_pitch_set: frozenset[int] = frozenset()
        self.same_set_streak: int = 0
        self.pending_leap_dir: int = 0                      # +1 up / -1 down after >7st leap
        self.last_finger: int | None = None
        self.same_finger_streak: int = 0
        self.finger_counts: list[int] = [0, 0, 0, 0, 0]     # [th, ff, mf, rf, lf]
        self.ep_motifs: Counter = Counter()
        self.last_onset_beat: float = -10.0
        self.onset_count: int = 0
        self.out_of_scale_count: int = 0
        self.chords_played: int = 0
        self.resolutions: int = 0
        self.novel_motifs: int = 0

    def _rolling_motif_count(self, motif) -> int:
        return sum(c[motif] for c in self.recent_ep_motifs)

    def step(self, onsets: list[tuple[int, float]], n_keys_down: int,
             effort: float, groove: Groove, beat: float, dt_beats: float,
             has_contact: bool = False, arm_speed: float = 0.0,
             active_fingers: tuple[int, ...] = ()) -> float:
        r = 0.0
        chord, _ = groove.chord_at(beat)
        chord_set = set(chord.chord_pcs)
        scale_set = set(chord.scale_pcs)

        # 1. Physical control: quiet arm (discourage dragging 1 finger via arm slide)
        #    + light effort cost; penalise mashing >4 keys at once
        r -= 0.02 * effort
        r -= 0.045 * min(arm_speed, 1.5)
        if n_keys_down > 4:
            r -= 0.15 * (n_keys_down - 4)
        # Anti-air-piano: tiny tactile grounding bonus + silence tax after 2 beats
        if has_contact:
            r += 0.006
        if beat - self.last_onset_beat > 2.0:
            r -= 0.018

        # Expire old unresolved tensions (>1.0 beat old)
        self.pending_tension = [(m, b) for m, b in self.pending_tension
                                if beat - b <= 1.0]

        if not onsets:
            return float(r)

        # Penalise accidental simultaneous adjacent-semitone clusters (>2 in one step)
        if len(onsets) >= 2:
            ms = sorted(m for m, _ in onsets)
            clashes = sum(1 for a, b in zip(ms, ms[1:]) if b - a == 1)
            if clashes >= 2:
                r -= 0.30 * clashes

        # Rhythmic pocket: distance to nearest swing subdivision (0, 0.5, 0.64, 1.0)
        frac = beat % 1.0
        grid_dist = min(abs(frac - g) for g in (0.0, 0.5, SWING_RATIO, 1.0))
        pocket = float(np.exp(-(grid_dist / 0.10) ** 2))

        # Rolling 2-beat density cap counts RHYTHMIC EVENTS (a 4-note chord = 1 event)
        while self.event_beats and beat - self.event_beats[0] > 2.0:
            self.event_beats.popleft()

        # Space / breath: spamming faster than 16th notes gets damped
        gap = beat - self.last_onset_beat
        breath_mult = 1.0 if gap >= 0.25 else 0.15

        # Filter out rapid same-key chatter first; track out-of-scale fraction
        clean_onsets: list[tuple[int, float]] = []
        for midi, vel in onsets:
            self.onset_count += 1
            if (midi % 12) not in scale_set:
                self.out_of_scale_count += 1
            prev_kb = self.last_key_beat.get(midi, -10.0)
            self.last_key_beat[midi] = beat
            if beat - prev_kb < 0.28:
                r -= 0.10
            else:
                clean_onsets.append((midi, vel))

        self.last_onset_beat = beat
        if not clean_onsets:
            return float(r)

        # Even past the density cap, wrong notes are NOT free
        if len(self.event_beats) >= 4:
            n_bad = sum(1 for m, _ in clean_onsets if (m % 12) not in scale_set)
            if n_bad:
                r -= 0.30 * (n_bad / len(clean_onsets))
            return float(r)
        self.event_beats.append(beat)

        # Anti-hammering & anti-ping-pong: decay back-to-back >=75%-overlapping sets,
        # and lightly damp A->B->A->B two-voicing alternation.
        cur_set = frozenset(m for m, _ in clean_onsets)
        overlap = (len(cur_set & self.last_pitch_set) /
                   max(1, len(cur_set), len(self.last_pitch_set)))
        ping_pong = (len(self.recent_sets) == 2 and cur_set == self.recent_sets[0]
                     and cur_set != self.recent_sets[1])
        if overlap >= 0.75:
            self.same_set_streak += 1
        elif ping_pong:
            self.same_set_streak = min(self.same_set_streak + 1, 3)
        else:
            self.same_set_streak = 0
            self.last_pitch_set = cur_set
        self.recent_sets.append(cur_set)

        if self.same_set_streak == 0:
            repeat_mult = 1.0
        elif self.same_set_streak == 1:
            repeat_mult = 0.45
        elif self.same_set_streak == 2:
            repeat_mult = 0.0
        else:
            repeat_mult = 0.0
            r -= 0.35

        # Score PER RHYTHMIC EVENT (averaged across simultaneous notes)
        n_ev = len(clean_onsets)
        ev_r = 0.0
        if 2 <= n_ev <= 4:
            ms = [m for m, _ in clean_onsets]
            distinct_chord_pcs = {m % 12 for m in ms if (m % 12) in chord_set}
            n_out = sum(1 for m in ms if (m % 12) not in scale_set)
            if len(distinct_chord_pcs) >= 2 and n_out == 0 and (max(ms) - min(ms)) <= 11:
                rich = self.w_voicing * (1.0 if len(distinct_chord_pcs) == 2 else 1.5)
                ev_r += rich * breath_mult * repeat_mult
                self.chords_played += 1

        harm_sum = 0.0
        ctrl_sum = 0.0
        res_bonus = 0.0
        for midi, vel in clean_onsets:
            pc = midi % 12
            vel_quality = float(np.exp(-((vel - 0.58) / 0.35) ** 2))
            # Only reward touch/pocket fully on in-scale notes so wrong notes stay < 0
            if pc in chord_set:
                harm_sum += self.w_harmony * 0.80
                ctrl_sum += self.w_control * vel_quality
                resolved = [p for p in self.pending_tension
                            if 1 <= abs(midi - p[0]) <= 2 and 0.25 <= beat - p[1] <= 1.0]
                if resolved:
                    res_bonus = max(res_bonus, self.w_harmony * 0.70)
                    self.resolutions += 1
                    self.pending_tension.clear()
            elif pc in scale_set:
                harm_sum += self.w_harmony * 0.35
                ctrl_sum += self.w_control * vel_quality
            else:
                # Strong penalty so random chromatic noodling stays strictly below scale/arpeggio
                # and pure wrong notes stay strictly negative.
                harm_sum -= self.w_harmony * 0.85
                if n_ev == 1 and vel >= 0.28:
                    self.pending_tension.append((midi, beat))

        # Melodic contour term on top voice: reward stepwise/arpeggio motion,
        # penalise random wide leaps (>7 st) unless followed by a step back.
        top_m = max(m for m, _ in clean_onsets)
        top_pc = top_m % 12
        contour_r = 0.0
        if self.recent_notes:
            prev_m, prev_b = self.recent_notes[-1]
            iv = top_m - prev_m
            aiv = abs(iv)
            if 1 <= aiv <= 4:
                contour_r += self.w_contour * 0.90
                if self.pending_leap_dir != 0 and np.sign(iv) == -self.pending_leap_dir:
                    contour_r += self.w_contour * 0.60  # leap-then-step-back recovery
                self.pending_leap_dir = 0
            elif 5 <= aiv <= 7:
                contour_r += self.w_contour * 0.25
                self.pending_leap_dir = 0
            elif aiv > 7:
                contour_r -= self.w_contour * 0.90
                self.pending_leap_dir = int(np.sign(iv))

        # Pocket only pays when the harmony isn't completely out-of-key
        mean_harm = harm_sum / n_ev
        pocket_r = (self.w_pocket * (pocket - 0.35)) if mean_harm >= 0.0 else 0.0
        base_score = mean_harm + (ctrl_sum / n_ev) + pocket_r + contour_r
        ev_r += (base_score + res_bonus) * breath_mult * repeat_mult

        # Gate novelty strictly on positive base_score AND in-scale top pitch;
        # key motif on (scale_degree_rel_root, contour_dir, qgap, chord_size).
        if self.recent_notes:
            prev_m, prev_b = self.recent_notes[-1]
            iv = top_m - prev_m
            c_dir = 0 if iv == 0 else (1 if 1 <= iv <= 4 else (2 if iv > 4 else (-1 if -4 <= iv <= -1 else -2)))
            deg = (top_pc - chord.root_pc) % 12
            qgap = int(np.clip(round((beat - prev_b) * 2.0), 0, 6))
            motif = (deg, c_dir, qgap, min(n_ev, 4))
            ep_c = self.ep_motifs[motif]
            roll_c = self._rolling_motif_count(motif)
            self.ep_motifs[motif] += 1
            if base_score > 0.0 and (top_pc in scale_set):
                novelty = 1.0 / np.sqrt(1.0 + 2.0 * ep_c + 0.15 * roll_c)
                ev_r += self.w_novelty * float(novelty) * breath_mult * repeat_mult
                if ep_c == 0 and roll_c < 3:
                    self.novel_motifs += 1
            if ep_c >= 3:
                ev_r -= 0.25

        # Finger-independence tracking & bonus (gated strictly on musically positive
        # in-scale events so it cannot be farmed by random flailing):
        # rewards rolling across thumb/index/middle/ring/pinky instead of dragging 1 finger.
        if active_fingers:
            for fi in active_fingers:
                if 0 <= fi < 5:
                    self.finger_counts[fi] += 1
            if len(active_fingers) == 1:
                cur_f = active_fingers[0]
                if cur_f == self.last_finger:
                    self.same_finger_streak += 1
                else:
                    self.same_finger_streak = 0
                    if base_score > 0.0 and (top_pc in scale_set) and self.last_finger is not None:
                        ev_r += 0.14 * breath_mult * repeat_mult
                self.last_finger = cur_f
                if self.same_finger_streak >= 3:
                    ev_r -= 0.12
            else:
                # Multi-finger touch resets single-finger drag streak
                self.same_finger_streak = 0
                if base_score > 0.0 and (top_pc in scale_set):
                    ev_r += 0.14 * breath_mult * repeat_mult
                self.last_finger = None

        self.recent_notes.append((top_m, beat))
        r += ev_r
        return float(r)


def register_midi_transcriptions(midi_dir: str = "data/midis",
                                 max_phrases: int = 12) -> list[str]:
    """Load real jazz `.mid` phrases from `midi_dir` into TRANSCRIPTIONS."""
    from . import midi_io
    corpus = midi_io.load_midi_corpus(midi_dir)
    if not corpus:
        return []
    # Pick evenly spaced phrases across all downloaded files for diversity
    step = max(1, len(corpus) // max_phrases)
    chosen = corpus[::step][:max_phrases]
    added = []
    for name, notes in chosen:
        TRANSCRIPTIONS[name] = Transcription(
            name=name,
            groove="ii_v_i_c",
            length_beats=16.0,
            notes=[NoteEvent(b, d, m, v) for b, d, m, v in notes],
        )
        added.append(name)
    return added
