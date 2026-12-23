"""XgoDuck Jump: one small two-footed hop on the spot, then stand still.

How the task is put together
----------------------------
A skill is a description of what we want, not a list of servo angles. This file
gives the trainer five things:

  clock         tells the policy how far into the jump it is (command slot)
  observations  what the policy can sense (inherited, 61 numbers)
  actions       what it controls: 14 joint targets, on top of an example hop
  rewards       a score for each moment, which is where "jump" is defined
  terminations  when an attempt has failed

It starts from the BallKick recipe, which already has a standing start, sensor
noise, servo variation and a fall check, removes the ball and adds the jump.

The clock
---------
Standing before a jump and standing after it look identical to the sensors, so
without a clock the policy could not know whether to jump or to stay put. The
clock is sent as [cos, sin, 0] in the three slots that hold the walking command,
exactly like GroundPick, so the 61-number input is unchanged. A runtime must
feed the same clock with period JUMP_PERIOD_S, starting at 0.

    phase   0.00 ... 0.25 ......... 0.50 .................. 1.00
            wind up | push off, fly, land | recover and stand
"""
from copy import deepcopy
from dataclasses import fields, replace

from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.robot.xgoduck_constants import XGODUCK_STAND_Z
from . import mdp
from . import xgoduck_jump_rewards as jump
from .microduck_ball_kick_env_cfg import (
    MicroduckBallKickRlCfg,
    make_microduck_ball_kick_env_cfg,
)
from .xgoduck_jump_action import ExampleHopActionCfg
from .xgoduck_physics import configure_xgoduck_physics
from .xgoduck_tricks_env_cfg import (
    add_non_foot_ground_failure,
    configure_trick_robot,
)

JUMP_PERIOD_S = 1.6
TAKEOFF = 0.25      # 0.40 s
FLIGHT_END = 0.50   # 0.80 s

# Deliberately small. See landing_force: a higher jump lands harder.
TARGET_CLEARANCE_M = 0.015
MAX_TAKEOFF_SPEED = 0.7
# The duck weighs about 7.8 N; allow roughly four times that before charging.
FREE_LANDING_FORCE_N = 30.0

# A hop found by searching over simple wind-up, push and tuck poses in simulation.
# (seconds, degrees away from standing for the left hip pitch, knee and ankle)
EXAMPLE_HOP = (
    (0.40, (-58.0, -8.0, 19.0)),   # wind up
    (0.06, (21.0, -48.0, 70.0)),   # push
    (0.04, (-50.0, 81.0, -18.0)),  # tuck the feet up
)

FEET = "feet_ground_contact"


def make_xgoduck_jump_env_cfg(play: bool = False):
    cfg = make_microduck_ball_kick_env_cfg(play=play)

    # ── Remove everything about the ball ─────────────────────────────────────
    cfg.scene.entities.pop("ball")
    cfg.events.pop("reset_ball")
    for name in ("ball_forward_velocity", "ball_speed_overshoot", "support_foot_grounded"):
        cfg.rewards.pop(name)
    for name in ("ball_position", "ball_velocity"):
        cfg.observations["critic"].terms.pop(name)
    cfg.scene.sensors = tuple(
        sensor for sensor in cfg.scene.sensors if sensor.name != "support_foot_ground_contact"
    )

    # ── Robot: XgoDuck body, standing start, any non-foot touch is a failure ──
    cfg = configure_trick_robot(cfg)
    spawn = cfg.events["set_ground_state"].params
    spawn["standing_z_min"] = XGODUCK_STAND_Z - 0.005
    spawn["standing_z_max"] = XGODUCK_STAND_Z + 0.005
    add_non_foot_ground_failure(cfg)
    # Half the cost of a BallKick fall: at the full cost, not trying is the best choice.
    cfg.rewards["failure"].weight = -10.0
    # Learn the jump first; add shoves once it works.
    cfg.events.pop("push_robot", None)
    cfg.curriculum.pop("push_magnitude", None)

    # A landing spike lasts a few milliseconds: keep all four physics substeps.
    feet = next(sensor for sensor in cfg.scene.sensors if sensor.name == FEET)
    feet.history_length = 4

    # ── Clock ────────────────────────────────────────────────────────────────
    # Two jumps per episode: the second starts from however the first one ended.
    cfg.episode_length_s = 2.0 * JUMP_PERIOD_S
    # BallKick's command has extra walking options that the clock does not take.
    clock_fields = {field.name for field in fields(mdp.GroundPickPhaseCommandCfg)}
    command = {k: v for k, v in vars(cfg.commands["twist"]).items() if k in clock_fields}
    command.update(
        class_type=mdp.GroundPickPhaseCommand, period=JUMP_PERIOD_S, randomize_phase=False,
    )
    cfg.commands["twist"] = mdp.GroundPickPhaseCommandCfg(**command)

    # ── Actions: the example hop plus the policy's corrections ───────────────
    cfg.actions["joint_pos"] = ExampleHopActionCfg(
        **vars(cfg.actions["joint_pos"]), command_name="twist",
        period=JUMP_PERIOD_S, keyframes=EXAMPLE_HOP,
    )

    # ── Rewards: the jump ────────────────────────────────────────────────────
    window = {"command_name": "twist"}
    cfg.rewards["jump_takeoff"] = RewardTermCfg(
        func=jump.jump_takeoff_speed, weight=80.0,
        params={**window, "start": TAKEOFF, "end": FLIGHT_END,
                "max_speed": MAX_TAKEOFF_SPEED},
    )
    cfg.rewards["jump_height"] = RewardTermCfg(
        func=jump.JumpHeight, weight=10.0,
        params={**window, "sensor_name": FEET, "start": TAKEOFF, "end": FLIGHT_END,
                "target_height": TARGET_CLEARANCE_M},
    )
    cfg.rewards["stand_after_jump"] = RewardTermCfg(
        func=jump.stand_after_jump, weight=4.0,
        params={**window, "sensor_name": FEET, "start": FLIGHT_END,
                "target_height": XGODUCK_STAND_Z, "height_std": 0.03, "pose_std": 0.5,
                "jump_term": "jump_height", "share_without_jump": 0.25},
    )

    # ── Rewards: how it should look, and what protects the hardware ──────────
    cfg.rewards["landing_force"] = RewardTermCfg(
        func=jump.landing_force, weight=-0.05,
        params={"sensor_name": FEET, "threshold": FREE_LANDING_FORCE_N},
    )
    cfg.rewards["horizontal_speed"] = RewardTermCfg(func=jump.horizontal_speed, weight=-2.0)
    cfg.rewards["leg_asymmetry"] = RewardTermCfg(
        func=jump.leg_asymmetry, weight=-1.0,
        params={
            f"asset_cfg_{side}": SceneEntityCfg(
                "robot", preserve_order=True,
                joint_names=tuple(f"{side}_{joint}" for joint in
                                  ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")),
            )
            for side in ("left", "right")
        },
    )
    # These two reward standing still at every moment, so they compete with the
    # jump. stand_after_jump does that job in the last half of the clock.
    cfg.rewards.pop("height_stand")
    cfg.rewards["pose_stand_legs"].weight = 0.5
    # Smoothness still matters for the servos, but BallKick's final -1.0 would
    # price a fast push-off out of reach.
    for stage in cfg.curriculum["action_rate_weight"].params["weight_stages"]:
        stage["weight"] = max(stage["weight"], -0.3)

    return configure_xgoduck_physics(cfg)


XgoduckJumpRlCfg = replace(
    deepcopy(MicroduckBallKickRlCfg), logger="tensorboard", experiment_name="xgoduck_jump",
    run_name="xgoduck", upload_model=False, max_iterations=3_000, save_interval=100,
)
# Start with less random movement than usual. At 1.0 rad the exploring itself makes a
# hopping duck fall, and training settles for a safe bob with the feet on the floor.
XgoduckJumpRlCfg.actor.distribution_cfg["init_std"] = 0.3
