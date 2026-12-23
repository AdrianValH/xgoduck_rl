"""Reward terms for the XgoDuck Jump task.

Each function is called once per policy step (50 Hz) for every simulated duck
and returns one number per duck. The weights live in xgoduck_jump_env_cfg.py.

All terms read the jump clock ("phase"), which runs from 0 to 1 once per jump.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.managers import RewardTermCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_SOLE_THICKNESS = 0.002  # mesh points this close to the lowest one belong to the sole


def _phase(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Recover the clock (0..1) from the [cos, sin, 0] command the policy sees."""
    command = env.command_manager.get_command(command_name)
    return (torch.atan2(command[:, 1], command[:, 0]) / (2.0 * math.pi)) % 1.0


def _in_window(phase: torch.Tensor, start: float, end: float) -> torch.Tensor:
    return ((phase >= start) & (phase < end)).float()


def _upright_gate(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1 when level, 0 at 30 degrees of tilt or more, so a tumble earns nothing."""
    up = -env.scene["robot"].data.projected_gravity_b[:, 2]
    limit = math.cos(math.radians(30.0))
    return torch.nan_to_num((up - limit) / (1.0 - limit), nan=0.0).clamp(0.0, 1.0)


def _airborne(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """True when neither foot touches the ground."""
    return ~(env.scene.sensors[sensor_name].data.found > 0).any(dim=1)


def _trunk_height(env: ManagerBasedRlEnv) -> torch.Tensor:
    z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    return torch.nan_to_num(z, nan=0.0)


def jump_takeoff_speed(
    env: ManagerBasedRlEnv, command_name: str, start: float, end: float, max_speed: float,
) -> torch.Tensor:
    """Push-off: upward trunk speed, counted so that one fast push beats a slow rise.

    Plain speed added up over time is just the distance risen, so standing up
    slowly would earn as much as jumping. Squaring it makes the speed matter:
    at ``max_speed`` the result is that speed in m/s, at half of it a quarter.
    The cap means a violent launch earns no extra.
    """
    vz = torch.nan_to_num(env.scene["robot"].data.root_link_lin_vel_w[:, 2], nan=0.0)
    window = _in_window(_phase(env, command_name), start, end)
    return vz.clamp(0.0, max_speed).square() / max_speed * window * _upright_gate(env)


class JumpHeight:
    """Flight: pay for every new millimetre of clearance under the LOWER foot.

    Only improvements on this jump's best clearance are paid, so one full jump
    earns the same total however long it takes, and hovering or hopping twice
    earns nothing extra. The result is a fraction of ``target_height`` divided
    by the time step, which cancels the reward manager's own dt scaling.

    Clearance is measured at the sole points of the foot mesh, so a foot that
    is raised but tipped with its toe near the floor does not count.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        model = env.sim.mj_model
        # At qpos0 all joints are zero and both soles are flat.
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        self._geoms, self._points = [], []
        for side in ("left", "right"):
            geom = model.geom(f"robot/{side}_foot_collision").id
            mesh = model.geom_dataid[geom]
            begin = model.mesh_vertadr[mesh]
            points = model.mesh_vert[begin:begin + model.mesh_vertnum[mesh]]
            z = points @ data.geom_xmat[geom].reshape(3, 3)[2]
            sole = points[z < z.min() + _SOLE_THICKNESS]
            self._geoms.append(geom)
            self._points.append(torch.tensor(sole, dtype=torch.float32, device=env.device))
        self.best = torch.zeros(env.num_envs, device=env.device)
        self.last_phase = torch.zeros(env.num_envs, device=env.device)

    def clearance(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        heights = []
        for geom, points in zip(self._geoms, self._points):
            up_row = env.sim.data.geom_xmat[:, geom].reshape(-1, 3, 3)[:, 2, :]
            lowest = (up_row @ points.T).amin(dim=-1)
            heights.append(env.sim.data.geom_xpos[:, geom, 2] + lowest)
        z = torch.minimum(*heights) - env.scene.terrain.env_origins[:, 2]
        return torch.nan_to_num(z, nan=0.0).clamp_min(0.0)

    def __call__(
        self, env: ManagerBasedRlEnv, command_name: str, sensor_name: str,
        start: float, end: float, target_height: float,
    ) -> torch.Tensor:
        phase = _phase(env, command_name)
        # The clock wrapped around: a new jump starts from zero.
        self.best = torch.where(phase < self.last_phase - 0.5, 0.0, self.best)
        self.last_phase = phase.clone()

        counts = _airborne(env, sensor_name).float() * _in_window(phase, start, end)
        height = self.clearance(env).clamp(max=target_height) * counts
        gain = (height - self.best).clamp_min(0.0)
        self.best = self.best + gain
        env.extras["log"]["Metrics/jump_height_mm"] = 1000.0 * self.best.max()
        # Mean over ducks whose flight window has closed: the height really reached.
        done = phase >= end
        if done.any():
            env.extras["log"]["Metrics/jump_height_mean_mm"] = 1000.0 * self.best[done].mean()
        return gain / target_height / env.step_dt * _upright_gate(env)

    def reset(self, env_ids=None) -> None:
        index = slice(None) if env_ids is None else env_ids
        self.best[index] = 0.0
        self.last_phase[index] = 0.0


def stand_after_jump(
    env: ManagerBasedRlEnv, command_name: str, sensor_name: str, start: float,
    target_height: float, height_std: float, pose_std: float,
    jump_term: str, share_without_jump: float,
) -> torch.Tensor:
    """Recovery: both feet down AND standing height AND home pose AND level.

    A duck that never left the floor gets only ``share_without_jump`` of this. The
    rest grows with the height of the jump it is landing from, otherwise standing
    still the whole time would be the easiest way to earn it.
    """
    robot = env.scene["robot"]
    grounded = (env.scene.sensors[sensor_name].data.found > 0).all(dim=1).float()
    height = torch.exp(-((_trunk_height(env) - target_height) / height_std) ** 2)
    error = torch.nan_to_num(
        robot.data.joint_pos - robot.data.default_joint_pos, nan=math.pi,
    )
    # The passive backlash hinges move at most 1.5 degrees, so they barely count.
    pose = torch.exp(-(error.square().sum(dim=-1) / 14.0) / pose_std**2)
    window = _in_window(_phase(env, command_name), start, 1.0)
    jump = env.reward_manager.get_term_cfg(jump_term)
    jumped = jump.func.best / jump.params["target_height"]
    earned = share_without_jump + (1.0 - share_without_jump) * jumped
    return grounded * height * pose * _upright_gate(env) * window * earned


def landing_force(
    env: ManagerBasedRlEnv, sensor_name: str, threshold: float,
) -> torch.Tensor:
    """Newtons of foot force above ``threshold``, at the worst physics substep."""
    history = env.scene.sensors[sensor_name].data.force_history
    total = torch.nan_to_num(history, nan=0.0).norm(dim=-1).sum(dim=1).amax(dim=-1)
    return (total - threshold).clamp(0.0, 200.0)


def horizontal_speed(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Squared sideways/forward trunk speed: jump up, not along."""
    velocity = env.scene["robot"].data.root_link_lin_vel_w[:, :2]
    return torch.nan_to_num(velocity, nan=0.0).square().sum(dim=-1).clamp(max=4.0)


def leg_asymmetry(env: ManagerBasedRlEnv, asset_cfg_left, asset_cfg_right) -> torch.Tensor:
    """Both legs should do the same. Mirrored joints have opposite signs, so sum = 0."""
    position = env.scene["robot"].data.joint_pos
    pair_sum = position[:, asset_cfg_left.joint_ids] + position[:, asset_cfg_right.joint_ids]
    return torch.nan_to_num(pair_sum, nan=0.0).abs().mean(dim=-1)
