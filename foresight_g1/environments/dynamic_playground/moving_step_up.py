"""Step onto a platform that slides sideways, and ride it.

This builds on the still-platform task. Every robot has its own platform speed,
which rises as the robot succeeds. Once G1 is over the platform, its speed is
judged relative to the platform, so riding along costs nothing.

G1 only reacts: it is told where the platform is now, never where it will be.
"""

import math
from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .step_up import (
    PLATFORM_LEVELS_M,
    StepUpCommand,
    StepUpCommandCfg,
    foresight_g1_step_up_env_cfg,
    platform_velocity_under,
    standing_on_platform,
    standing_still,
)


# The platform's fastest speed, reached in the middle of each slide. The last
# one is the original platform motion: 0.75 m to each side in 4 s.
SPEED_LEVELS_MPS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
AMPLITUDE_M = 0.75

# How much each new episode counts in the running success rate of its speed.
SUCCESS_RATE_UPDATE = 0.01


# Commands.


class MovingStepUpCommand(StepUpCommand):
    """The step-up command, plus every robot's own platform motion."""

    cfg: "MovingStepUpCommandCfg"

    def __init__(self, cfg: "MovingStepUpCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.speeds_mps = torch.tensor(cfg.speed_levels_mps, device=self.device)
        # The level a robot has worked up to, and the one it is on right now.
        self.best_level = torch.full(
            (self.num_envs,),
            cfg.start_speed_level,
            device=self.device,
            dtype=torch.long,
        )
        self.speed_level = self.best_level.clone()
        self.success_rate = torch.zeros(len(cfg.speed_levels_mps), device=self.device)
        self.phase = 2.0 * math.pi * torch.rand(self.num_envs, device=self.device)

    @property
    def peak_speed(self) -> torch.Tensor:
        return self.speeds_mps[self.speed_level]

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        # Meet the platform at a different point of its slide every time.
        self.phase[env_ids] = (
            2.0 * math.pi * torch.rand(len(self.phase[env_ids]), device=self.device)
        )
        return super().reset(env_ids)


@dataclass(kw_only=True)
class MovingStepUpCommandCfg(StepUpCommandCfg):
    start_level: int = len(PLATFORM_LEVELS_M) - 1
    start_speed_level: int = 3
    speed_levels_mps: tuple[float, ...] = SPEED_LEVELS_MPS

    def build(self, env: ManagerBasedRlEnv) -> MovingStepUpCommand:
        return MovingStepUpCommand(self, env)


# Platform motion.


def move_platforms(env: ManagerBasedRlEnv, env_ids, asset_cfg: SceneEntityCfg) -> None:
    """Slide every platform sinusoidally along Y at its robot's speed."""
    del env_ids
    command = env.command_manager.get_term("twist")
    speed = command.peak_speed
    time_s = env.common_step_counter * env.step_dt
    angle = speed / AMPLITUDE_M * time_s + command.phase

    # Still platforms stay centred.
    y = torch.where(speed > 0.0, AMPLITUDE_M * torch.sin(angle), 0.0)
    y_velocity = speed * torch.cos(angle)
    env.scene[asset_cfg.name].write_joint_state_to_sim(
        y.unsqueeze(1), y_velocity.unsqueeze(1)
    )


def platform_speed_curriculum(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor, practice_fraction: float
) -> dict[str, torch.Tensor]:
    """Speed the platform up after a success and slow it down after a failure.

    Most episodes use a random speed up to the robot's own level, still platforms
    included. Without that, G1 learns the fast platforms and forgets the slow ones.
    Only episodes at the robot's own level change it.
    """
    command = env.command_manager.get_term("twist")
    env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]

    # Judge full episodes and falls only. The very first reset has no episode.
    ids = env_ids[
        ~command.is_flat[env_ids] & (env.episode_length_buf[env_ids] > 0)
    ]
    timed_out = env.termination_manager.time_outs[ids]
    success = timed_out & standing_on_platform(env)[ids]
    still = timed_out & standing_still(env)[ids]

    level = command.speed_level[ids]
    for index in level.unique():
        episodes = success[level == index].float()
        keep = (1.0 - SUCCESS_RATE_UPDATE) ** len(episodes)
        command.success_rate[index] = (
            keep * command.success_rate[index] + (1.0 - keep) * episodes.mean()
        )

    best = command.best_level[ids]
    at_best = level == best
    best = best + torch.where(success, 1, -1) * at_best
    top_level = len(command.speeds_mps) - 1
    best = best.clamp(0, top_level)
    command.best_level[ids] = best

    any_speed = (torch.rand(len(ids), device=env.device) * (best + 1)).long()
    practise = torch.rand(len(ids), device=env.device) < practice_fraction
    command.speed_level[ids] = torch.where(practise, any_speed, best)

    best_levels = command.best_level[~command.is_flat]
    zero = torch.zeros((), device=env.device)
    return {
        "platform_speed_mps": command.speeds_mps[best_levels].mean(),
        "at_full_speed": (best_levels == top_level).float().mean(),
        "success": success.float().mean() if len(ids) > 0 else zero,
        "standing_still": still.float().mean() if len(ids) > 0 else zero,
        **{
            f"success_at_{speed:.1f}_mps": rate
            for speed, rate in zip(
                command.cfg.speed_levels_mps, command.success_rate.clone()
            )
        },
    }


# Observations.


def platform_motion(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Platform velocity and centre, seen from the robot. For the critic only."""
    command = env.command_manager.get_term("twist")
    robot = env.scene["robot"].data
    body = command.platform_body_ids[0]
    offset_w = torch.zeros(env.num_envs, 3, device=env.device)
    offset_w[:, :2] = command.stop_point_w - robot.root_link_pos_w[:, :2]
    velocity_w = command.platform.data.body_link_lin_vel_w[:, body]
    seen = [
        quat_apply_inverse(robot.root_link_quat_w, vector)[:, :2]
        for vector in (velocity_w, offset_w)
    ]
    return torch.cat(seen, dim=1) * (~command.is_flat)[:, None]


# Rewards.


def track_velocity_over_support(
    env: ManagerBasedRlEnv, std: float, command_name: str
) -> torch.Tensor:
    """Upstream velocity tracking, relative to the platform once G1 is over it."""
    robot = env.scene["robot"].data
    support_w = platform_velocity_under(env, robot.root_link_pos_w[:, None, :2])[:, 0]
    actual = robot.root_link_lin_vel_b - quat_apply_inverse(
        robot.root_link_quat_w, support_w
    )
    command = env.command_manager.get_command(command_name)
    xy_error = (command[:, :2] - actual[:, :2]).square().sum(dim=1)
    return torch.exp(-(xy_error + 2.0 * actual[:, 2].square()) / std**2)


def feet_slip_over_support(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Upstream foot slip, relative to the platform for feet that are over it."""
    robot = env.scene[asset_cfg.name].data
    foot_pos = robot.site_pos_w[:, asset_cfg.site_ids, :2]
    foot_velocity = robot.site_lin_vel_w[:, asset_cfg.site_ids]
    slip = (foot_velocity - platform_velocity_under(env, foot_pos))[..., :2].norm(dim=-1)
    in_contact = env.scene[sensor_name].data.found > 0

    twist = env.command_manager.get_command(command_name)
    active = twist[:, :2].norm(dim=1) + twist[:, 2].abs() > command_threshold
    mean_slip = (slip * in_contact).sum() / in_contact.sum().clamp(min=1)
    env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip
    return (slip.square() * in_contact).sum(dim=1) * active


# Environment.


def foresight_g1_moving_step_up_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the moving-platform step-up environment."""

    cfg = foresight_g1_step_up_env_cfg(play=play)
    # Long enough to get aboard and ride through at least one full slide.
    cfg.episode_length_s = 16.0

    twist = cfg.commands["twist"]
    cfg.commands["twist"] = MovingStepUpCommandCfg(
        entity_name=twist.entity_name,
        resampling_time_range=twist.resampling_time_range,
        rel_standing_envs=twist.rel_standing_envs,
        heading_command=twist.heading_command,
        heading_control_stiffness=twist.heading_control_stiffness,
        debug_vis=twist.debug_vis,
        ranges=twist.ranges,
        viz=twist.viz,
        start_speed_level=len(SPEED_LEVELS_MPS) - 1 if play else 3,
    )
    cfg.events["move_platform"] = EventTermCfg(
        func=move_platforms,
        mode="step",
        params={"asset_cfg": SceneEntityCfg("moving_platform")},
    )
    # The platform's height stays at 10 cm. Its speed is what gets harder.
    cfg.curriculum = (
        {}
        if play
        else {
            "platform_speed": CurriculumTermCfg(
                func=platform_speed_curriculum, params={"practice_fraction": 0.7}
            )
        }
    )

    # The policy's own inputs stay the same. Only the critic, which is not used
    # after training, sees the platform's motion.
    cfg.observations["critic"].terms["platform_motion"] = ObservationTermCfg(
        func=platform_motion
    )

    cfg.rewards["track_linear_velocity"].func = track_velocity_over_support
    cfg.rewards["foot_slip"].func = feet_slip_over_support

    return cfg
