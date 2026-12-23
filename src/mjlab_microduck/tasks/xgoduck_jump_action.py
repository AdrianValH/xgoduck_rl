"""Joint targets for the XgoDuck Jump task: a built-in example hop plus corrections.

    joint target = standing pose + example hop at this moment + policy output

A hop needs several joints to push within a few hundredths of a second. Random
exploring almost never finds that, and training then settles for standing still.
With the example built in, every duck hops from the first attempt, and the policy
only has to learn the corrections that keep it on its feet.

A runtime has to add the same example hop to the policy output. The "last action"
part of the policy input stays the policy's own output, without the example.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

# Policy output order: left leg 0-4, neck and head 5-8, right leg 9-13.
LEFT_LEG = (2, 3, 4)  # hip pitch, knee, ankle
RIGHT_LEG = (11, 12, 13)


@dataclass(kw_only=True)
class ExampleHopActionCfg(JointPositionActionCfg):
    command_name: str
    period: float
    # (seconds, (hip pitch, knee, ankle)): degrees away from standing for the left
    # leg. The right leg is mirrored. After the last one the example is standing.
    keyframes: tuple[tuple[float, tuple[float, float, float]], ...]

    def build(self, env) -> ExampleHopAction:
        return ExampleHopAction(self, env)


class ExampleHopAction(JointPositionAction):
    cfg: ExampleHopActionCfg

    def __init__(self, cfg: ExampleHopActionCfg, env):
        super().__init__(cfg, env)
        # One row per policy step of the clock, so a keyframe starts on an exact step.
        self._steps = round(cfg.period / env.step_dt)
        self._example = torch.zeros(self._steps, self.action_dim, device=self.device)
        start = 0
        for seconds, degrees in cfg.keyframes:
            end = start + round(seconds / env.step_dt)
            left = torch.deg2rad(torch.tensor(degrees, device=self.device))
            self._example[start:end, LEFT_LEG] = left
            self._example[start:end, RIGHT_LEG] = -left
            start = end

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        clock = self._env.command_manager.get_command(self.cfg.command_name)
        phase = (torch.atan2(clock[:, 1], clock[:, 0]) / (2.0 * torch.pi)) % 1.0
        step = (phase * self._steps).round().long() % self._steps
        self._processed_actions = self._processed_actions + self._example[step]
