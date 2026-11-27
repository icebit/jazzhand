# jazzhand

A simulated robot hand at a piano that learns jazz by practicing.

Two Shadow Hands sit at a physically simulated 88-key piano in MuJoCo. Notes are
whatever keys the fingers actually push down, so wrong notes, missed notes and
clumsy fingering all come from the physics.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mjpython scripts/demo_voicings.py --viewer     # macOS interactive viewer
python scripts/demo_voicings.py --out out/demo.mp4
```

## Layout

| path | what |
|---|---|
| `jazzhand/piano.py` | procedural 88-key piano, key-state reader |
| `jazzhand/scene.py` | piano + Shadow Hands on arm carriages |
| `jazzhand/ik.py` | actuator-space IK + physics-aware fingering search |
| `jazzhand/player.py` | scripted performer, onset detection, scoring, A/V render |
| `jazzhand/audio.py` | small synth for renders |
| `scripts/demo_voicings.py` | ii-V-I-VI, LH shells + RH rootless, Charleston comp |
| `third_party/shadow_hand` | MuJoCo Menagerie Shadow Hand (Apache-2.0) |

## Roadmap

1. Scripted teacher plays voicings cleanly (in progress)
2. Gymnasium env + PPO: the hand practices chords by itself
3. Practice journal: a checkpoint, clip and metrics after every session
4. Curriculum through jazz vocabulary, a critic, the player's own ratings, and a novelty bonus
5. MJX for massively parallel practice; Blender renders
