# jazzhand

A simulated Shadow Hand at a piano in MuJoCo that learns to play jazz by practicing.

Nothing here fakes the sound — notes, timing, and velocity come from whatever keys the fingers physically push down. The goal is to treat ideation and execution as one continuous act rather than a MIDI generator driving robot servos: let the hand shed a few transcriptions by repetition, then turn it loose over a backing track to improvise and see where it goes.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Scripted / practised ii-V-I-VI demo
mjpython scripts/demo_voicings.py --viewer
python scripts/demo_voicings.py --out out/demo.mp4

# Grow an embodied hand (transcriptions -> free play, saves clips + checkpoints)
python scripts/grow.py
```

## Layout

| path | what |
|---|---|
| `jazzhand/piano.py` | 88-key hinged piano, strike velocity, sustain/decay tracker |
| `jazzhand/scene.py` | piano + Shadow Hand(s) on arm carriages + tactile contacts |
| `jazzhand/music.py` | backing grooves (bass + ride), transcriptions, discovery reward |
| `jazzhand/embodied_env.py` | unified 50 Hz env (`transcribe` and `discover` modes) |
| `jazzhand/agent.py` | recurrent GRU-PPO policy |
| `jazzhand/ik.py`, `practice.py`, `player.py` | IK baseline, CMA-ES voicing practice, scripted performer |
| `jazzhand/audio.py` | small additive synth for renders |
| `scripts/grow.py` | multi-day training + audition clips (`out/maturation/`) |
| `scripts/demo_voicings.py`, `practice.py`, `score_demo.py` | voicing demo and CMA-ES practice scripts |
| `third_party/shadow_hand` | MuJoCo Menagerie Shadow Hand (Apache-2.0) |

## Where it's headed

- Shed short jazz transcriptions by repetition, then improvise freely over grooves with the reference turned off
- Track maturation across checkpoints and audition clips in `journal/`
- Scale up physics throughput (multi-core locally, MuJoCo Warp on GPU later)
- Blender export for renders
