# jazzhand — Claude Code handoff

Physics-simulated Shadow Hand(s) at an 88-key piano in MuJoCo. Long-term goal:
a hand that *practices* (RL) and matures from beginner to advanced jazz
comping/lines, with a practice journal of checkpoints + recordings so Sam can
watch it grow and steal ideas from it. Sam is a jazz pianist + SWE (Rust/DSP
interests) — talk to him as both.

## Architecture (planned, see README for rationale)
- **Motor learner** (hand gets better): RL policy, small MLP. Reward = target
  keys down on time, wrong keys up, low effort. Scale up later with MJX (needs
  NVIDIA GPU; Sam is on an M-series Mac → CPU/SB3 locally, MJX on a cloud box).
- **Musical learner** (ideas get better): curriculum (shells → rootless →
  guide tones → enclosures → comping rhythm → motifs), critic trained on PiJAMA,
  Sam's ratings, novelty bonus.
- **Vocabulary library as data** (voicings/licks with mastery scores), not just
  weights — browsable, inspectable.

## What exists and works
- `jazzhand/piano.py` — procedural 88-key piano. Keys are counterweighted
  levers (gravcomp) on a hinge at y=0.30 with spring; `KeyReader` gives depth /
  down / notes_down. Collision bits: hands 1, keys contype 2, keybed/fallboard
  contype 4 (keys never touch the keybed — that bug ate an hour).
- `jazzhand/scene.py` — builds piano + left/right Shadow Hands from Menagerie
  (vendored in `third_party/shadow_hand`) via `MjSpec.attach`, each on an x/y/z
  carriage with position actuators. Hand bodies gravity-compensated. Fingertip
  sites `{rh,lh}_{th,ff,mf,rf,lf}tip`. Cameras: player, side, top.
  **`spec.compiler.degree = False` is required** (MjSpec defaults to degrees).
- `jazzhand/ik.py` — actuator-space IK (finite-diff Jacobian, damped LS with a
  relaxed-hand prior) + `plan_chord`: brute-forces every finger assignment and
  picks the most comfortable one. Already produces sane fingerings
  (e.g. Dm9 RH F A C E → 1-2-4-5).
- `jazzhand/player.py` — scripted performer: plans each voicing, drives the
  hands through hover → press → release, detects real key onsets in physics,
  scores precision/recall, renders mp4 with audio.
- `jazzhand/audio.py` — tiny additive EP-ish synth for renders.
- `scripts/demo_voicings.py` — ii-V-I-VI turnaround, LH shells + RH rootless,
  Charleston rhythm. `--viewer` for interactive.

## Current status / immediate next steps
1. **Pressing works but is partial.** Holding the Dm9 RH voicing: A4 and C5 go
   fully down; F4 (thumb) reaches ~24%, E5 (pinky) ~49%. Threshold is 50%.
   Likely fixes, in order: raise finger position-actuator `kp`/`forcerange`
   (Menagerie defaults kp≈1, ±1 N·m are weak for keys), push slide_z target a
   bit lower when pressing, and/or lower key spring `SPRING_K`. Check
   `qpos_spring` actually picks up `SPRING_PRELOAD` now that degrees are off.
2. Re-run `scripts/demo_voicings.py`, iterate until score recall ≳ 0.9.
   The first full render took ~3 min on 2 CPU cores.
3. Build `jazzhand/env.py` (Gymnasium): one hand, task = press a chord from the
   current curriculum stage; obs = hand qpos/qvel, key depths in a window,
   target mask, fingertip-to-target vectors; action = delta ctrl; reward as
   above. Use the IK teacher for optional behaviour-cloning warm start.
4. `scripts/train.py` with SB3 PPO; every N updates = one "practice session":
   save checkpoint, render a clip, append to `journal/journal.jsonl`
   (tempo, accuracy, effort, vocabulary mastered).
5. Blender export of trajectories for pretty renders (Sam has Blender chops).

## Conventions
- World: x along keyboard (middle C at x≈0), y into keys (fronts at y=0,
  pianist at y<0), z up.
- Run headless with `MUJOCO_GL=egl` on Linux; on macOS just run normally
  (`mjpython` for `mujoco.viewer.launch_passive`).
