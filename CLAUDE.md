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
  sites `{rh,lh}_{th,ff,mf,rf,lf}tip`. Cameras: player, side, top, plus free-camera
  presets `hands` (3/4 from the far side; default for renders) and `hands_front`.
  **`spec.compiler.degree = False` is required** (MjSpec defaults to degrees).
- `jazzhand/ik.py` — actuator-space IK (finite-diff Jacobian, damped LS with a
  relaxed-hand prior) + `plan_chord`: brute-forces every finger assignment and
  picks the most comfortable one. Already produces sane fingerings
  (e.g. Dm9 RH F A C E → 1-2-4-5).
- `jazzhand/player.py` — scripted performer: plans each voicing, drives the
  hands through hover → press → release, detects real key onsets in physics,
  scores precision/recall, renders mp4 with audio.
- `jazzhand/practice.py` — **practice mode**: learns a voicing by ear. Starts
  from the IK teacher's shape, then CMA-ES corrects the press pose using what
  the physics actually sounded (right notes on time, no others, incl. on the
  lift-off, from randomly sloppy arrivals). Tries the teacher's next fingerings
  if one won't come clean. A trial is ~20 ms. Output is a `Voicing` (notes,
  fingering, poses, mastery = clean rate over 8 perturbed arrivals, history)
  in the `Library` → `vocab/library.json` (committed: it's the vocabulary).
  Sessions append to `journal/practice.jsonl` (gitignored).
- `jazzhand/audio.py` — tiny additive EP-ish synth for renders.
- `scripts/demo_voicings.py` — ii-V-I-VI turnaround, LH shells + RH rootless,
  Charleston rhythm. Plays practised voicings from the library, IK for the
  rest; `--teacher` = IK only. `--viewer` for interactive.
- `scripts/practice.py` — practise the demo voicings (`--again`, `--only G13`,
  `--budget N`). Full from-scratch session ~5 min on the Mac.
- `scripts/score_demo.py` — physics-only score + every miss/extra, ~1 s with
  the library (IK planning adds ~7 s). The tuning loop.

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
2. **Precision fixed by practice, not by smarter IK: 0.93 precision, 0.97
   recall (6 wrong notes, was 38).** IK-only is 0.75 / 0.96. The wrong notes
   were neighbour keys brushed (fingers ~17 mm wide on 22.4 mm keys; a key
   sounds after 5 mm). A geometric keep-out term in the IK was tried and
   dropped: 0.67 → 0.71 for 9× slower planning, because the gap was between
   the plan and the compliant physics. Practice closes that loop.
   Lessons baked into practice: trials must look like the tune (short settle,
   perturbed arrival, notes on time, include the release), a bad session must
   not overwrite a good voicing, and choose fingerings by reliability first.
   Practice rediscovered pianist fingerings the IK teacher missed: 5-1 for LH
   7th shells (teacher said 4-1, which never came clean), 1-2-4-5 for RH Dm9.
   **Shadow Hand span is only ~a 7th** (thumb→5 ≈ 13–14 cm vs a human octave).
   Still open: RH A7b13 (C# F G Bb) only 62% mastery (Ab4/E4 brushed); one B3
   on the final C6/9; G13 E5 occasionally late in context. The gap left is
   *transitions*: voicings are practised alone, but the tune arrives from the
   previous chord. Next: practise changes (pairs like Dm9→G13), i.e. optimise
   the travel too.
3. Build `jazzhand/env.py` (Gymnasium): one hand, task = press a chord from the
   current curriculum stage; obs = hand qpos/qvel, key depths in a window,
   target mask, fingertip-to-target vectors; action = delta ctrl; reward as
   above. Warm-start from the practised library (demonstrations), not raw IK.
4. `scripts/train.py` with SB3 PPO; every N updates = one "practice session":
   save checkpoint, render a clip, append to `journal/journal.jsonl`
   (tempo, accuracy, effort, vocabulary mastered).
5. Blender export of trajectories for pretty renders (Sam has Blender chops).

## Conventions
- World: x along keyboard (middle C at x≈0), y into keys (fronts at y=0,
  pianist at y<0), z up.
- Run headless with `MUJOCO_GL=egl` on Linux; on macOS just run normally
  (`mjpython` for `mujoco.viewer.launch_passive`).
