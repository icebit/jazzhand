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
1. **Pressing fixed: demo recall 0.99 (76/77), precision 0.67.** Full render
   ~30 s on an M-series Mac. Finger strength was never the issue (finger
   actuators sat at ~2% of forcerange). What was wrong, and the fixes:
   - The soft Menagerie wrist (kp 8–10) folded under key reaction force, so the
     hand rocked on the first fingers to bottom out and lifted thumb/pinky off.
     → wrist kp 60, carriage kp 4000 (`scene.py`). Stiff base, soft fingers.
   - Tip sites were ~8 mm inside the phalanx; now on the measured skin contact
     patch (left thumb mirrored). `ik.PAD_OFFSET` is the residual skin depth.
   - Plan = touch pose (skin on keys) → press pose (whole-hand IK to
     `PRESS_DEPTH`=22 mm below touch, past the keybed, so fingers stay loaded).
   - IK tip y is a band along the key (`ik.key_target`), not a point: long
     fingers land deeper than the thumb. That buys ~1 cm of span; white-key
     band capped at front+3 cm so fingers stay clear of the black keys.
   - Player: 0.8 s lead-in, joints initialised at the start pose, and the hand
     arcs up (`TRAVEL_LIFT`) between voicings.
   **Shadow Hand span is only ~a 7th** (thumb→5 ≈ 13–14 cm vs a human octave).
2. **Remaining precision problem: neighbour keys brushed at onsets.** Mostly
   the LH thumb grazing the key below (B3 under C4, E3 under F3), and the RH
   pinky at full stretch (D5 when reaching for E5 in G13), plus a few black
   keys. Fingers are ~16–17 mm wide on 22.4 mm keys, so there's ±3 mm of slack.
   Ideas: a lateral-clearance term in the IK (distance from the finger mesh to
   the neighbour keys), have the fingering cost reject plans with |x err| > 2 mm,
   or let the RL policy learn it (this is exactly what the reward punishes).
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
