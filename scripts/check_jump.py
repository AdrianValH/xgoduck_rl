"""Test an exported jump policy: how often it lands, how high it hops, and a slow clip.

Training clips include the random movements used for exploring, which hide a hop
of about one centimetre. This runs the exported ONNX file without them.

    uv run python scripts/check_jump.py jump.onnx --video-file jump.mp4
"""
from dataclasses import dataclass

import mediapy
import numpy as np
import onnxruntime as ort
import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.viewer import ViewerConfig

TASK = "Mjlab-Jump-Flat-XgoDuck"
SLOW_MOTION = 4


@dataclass(frozen=True)
class CheckConfig:
    onnx_file: tyro.conf.Positional[str]
    video_file: str | None = None
    num_envs: int = 64
    device: str | None = None


def main(cfg: CheckConfig) -> None:
    device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    # The training version of the task, so every duck gets a different battery,
    # friction, servo delay and sensor error.
    env_cfg = load_env_cfg(TASK)
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.scene.env_spacing = 0.0  # each duck has its own world; film them at one spot
    env_cfg.events["reset_base"].params["pose_range"].update(x=(0.0, 0.0), y=(0.0, 0.0))
    env_cfg.viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.WORLD, lookat=(0.0, 0.0, 0.09),
        distance=0.6, elevation=-6.0, azimuth=120.0, max_extra_envs=0,
        width=640, height=480,
    )
    env = ManagerBasedRlEnv(
        cfg=env_cfg, device=device, render_mode="rgb_array" if cfg.video_file else None,
    )
    policy = ort.InferenceSession(cfg.onnx_file, providers=["CPUExecutionProvider"])
    height_term = env.reward_manager.get_term_cfg("jump_height")
    height, goal = height_term.func, height_term.params["target_height"]

    obs, _ = env.reset()
    fell = torch.zeros(cfg.num_envs, dtype=torch.bool, device=env.device)
    best = torch.zeros(cfg.num_envs, device=env.device)
    frames = []
    for _ in range(env.max_episode_length):
        rows = obs["actor"].cpu().numpy().astype(np.float32)
        actions = np.concatenate([policy.run(None, {"obs": row[None]})[0] for row in rows])
        obs, _, terminated, _, _ = env.step(torch.from_numpy(actions).to(env.device))
        # A duck that falls starts again on its own: ignore it from then on.
        fell |= terminated
        best = torch.where(fell, best, torch.maximum(best, height.best))
        if cfg.video_file:
            frames.append(env.render())

    millimetres = 1000.0 * best
    print(f"Ducks tested:            {cfg.num_envs}, two jumps each")
    print(f"Stayed on their feet:    {100.0 * (~fell).float().mean():.0f}%")
    print(f"Best hop, average duck:  {millimetres.mean():.1f} mm (goal {1000.0 * goal:.0f} mm)")
    if cfg.video_file:
        mediapy.write_video(cfg.video_file, frames, fps=1.0 / env.step_dt / SLOW_MOTION)
        print(f"Clip at 1/{SLOW_MOTION} speed:       {cfg.video_file}")
    env.close()


if __name__ == "__main__":
    main(tyro.cli(CheckConfig))
