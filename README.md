# jazzhand

A simulated Shadow Hand at a piano in MuJoCo that learns to play jazz by practicing.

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
