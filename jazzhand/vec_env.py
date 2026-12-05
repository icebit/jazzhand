"""Multi-core parallel runner for EmbodiedJazzEnv.

Spawns N worker processes (one MuJoCo simulation per CPU core) and steps them
in parallel over Pipes so a single batched policy pass drives all N hands at
once. Uses `spawn` so MuJoCo + PyTorch stay fork-safe on macOS and Linux.
"""
from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np

from . import music
from .embodied_env import EmbodiedJazzEnv


def _worker(conn, kwargs: dict):
    # Prevent BLAS/OpenMP threads inside each worker from oversubscribing cores
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    midi_dir = kwargs.pop("midi_dir", None)
    if midi_dir:
        music.register_midi_transcriptions(midi_dir)
    env = EmbodiedJazzEnv(**kwargs)
    conn.send((env.obs_dim, env.act_dim))
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs, _ = env.reset(seed=payload)
                conn.send(obs)
            elif cmd == "step":
                obs, rew, term, trunc, info = env.step(payload)
                done = term or trunc
                if done:
                    info["final_obs"] = obs
                    info["truncated"] = bool(trunc and not term)
                    obs, _ = env.reset()
                conn.send((obs, rew, done, info))
            elif cmd == "set_mode":
                if len(payload) == 4:
                    mode, groove, trans, keys = payload
                else:
                    mode, groove, trans = payload
                    keys = None
                env.set_mode(mode, groove=groove, transcription=trans, keys=keys)
                conn.send(True)
            elif cmd == "close":
                break
    finally:
        conn.close()


class VecEmbodiedEnv:
    """Runs N copies of EmbodiedJazzEnv across N CPU cores in parallel."""

    def __init__(self, n_envs: int, base_seed: int = 0, **env_kwargs):
        self.n_envs = n_envs
        self.closed = False
        ctx = mp.get_context("spawn")
        self._parents = []
        self._procs = []
        for i in range(n_envs):
            parent, child = ctx.Pipe()
            kw = dict(env_kwargs, seed=base_seed + i * 101)
            p = ctx.Process(target=_worker, args=(child, kw), daemon=True)
            p.start()
            child.close()
            self._parents.append(parent)
            self._procs.append(p)
        dims = [p.recv() for p in self._parents]
        self.obs_dim, self.act_dim = dims[0]

    def set_mode(self, mode: str, groove: str | None = None,
                 transcription: str | None = None,
                 keys: tuple[int, ...] | list[int] | None = None) -> None:
        for p in self._parents:
            p.send(("set_mode", (mode, groove, transcription, keys)))
        for p in self._parents:
            p.recv()

    def set_worker_modes(self, configs: list[tuple]) -> None:
        """Assign each parallel worker its own (mode, groove, transcription[, keys])."""
        for i, p in enumerate(self._parents):
            cfg = configs[i % len(configs)]
            p.send(("set_mode", cfg))
        for p in self._parents:
            p.recv()

    def reset(self, base_seed: int | None = None) -> np.ndarray:
        for i, p in enumerate(self._parents):
            seed = None if base_seed is None else base_seed + i * 101
            p.send(("reset", seed))
        return np.stack([p.recv() for p in self._parents], axis=0)

    def step(self, actions: np.ndarray):
        for i, p in enumerate(self._parents):
            p.send(("step", actions[i]))
        results = [p.recv() for p in self._parents]
        obs = np.stack([r[0] for r in results], axis=0)
        rews = np.array([r[1] for r in results], dtype=np.float32)
        dones = np.array([r[2] for r in results], dtype=np.float32)
        infos = [r[3] for r in results]
        return obs, rews, dones, infos

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for p in self._parents:
            try:
                p.send(("close", None))
                p.close()
            except OSError:
                pass
        for proc in self._procs:
            proc.join(timeout=2.0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
