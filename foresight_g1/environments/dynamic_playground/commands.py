"""Velocity commands that steer G1 to a stop point in front of the platform."""

from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from mjlab.utils.lab_api.math import wrap_to_pi


def steer(
    cfg: "StopPointCommandCfg",
    offset: torch.Tensor,
    yaw_error: torch.Tensor,
    is_at_point: torch.Tensor,
    is_holding: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the (vx, vy, yaw rate) command, and the updated two flags.

    `offset` points from the pelvis to the stop point, seen from the robot.
    `yaw_error` is how far the robot still has to turn left.
    """
    distance = offset.norm(dim=1)

    # Stop inside the inner radius. Only walk again if pushed past the
    # outer one, so G1 does not keep shuffling around the stop point.
    radius = torch.where(is_at_point, cfg.resume_radius_m, cfg.stop_radius_m)
    is_at_point = distance < radius

    # Then finish turning before standing still.
    yaw_limit = torch.where(is_holding, cfg.resume_yaw_rad, cfg.stop_yaw_rad)
    is_holding = is_at_point & (yaw_error.abs() < yaw_limit)

    # Slow down on the way in, but never below a speed the policy walks at.
    speed = (cfg.position_gain * distance).clamp(cfg.min_speed_mps, cfg.max_speed_mps)
    velocity = offset / distance.clamp(min=1e-6)[:, None] * speed[:, None]
    velocity = velocity * ~is_at_point[:, None]

    # Turning on the spot needs a minimum rate, or the policy just stands.
    yaw_rate = (cfg.yaw_gain * yaw_error).clamp(
        -cfg.max_yaw_rate_radps, cfg.max_yaw_rate_radps
    )
    turn_rate = yaw_rate.sign() * yaw_rate.abs().clamp(min=cfg.min_turn_rate_radps)
    yaw_rate = torch.where(is_at_point, turn_rate, yaw_rate)
    command = torch.cat([velocity, yaw_rate[:, None]], dim=1)
    return command * ~is_holding[:, None], is_at_point, is_holding


class StopPointCommand(UniformVelocityCommand):
    """Walk to a point in front of the platform, face it, then stand still.

    It reads the platform pose straight from the simulator, so this is a
    privileged controller, not perception. The policy still receives only the
    usual (vx, vy, yaw rate) command.
    """

    cfg: "StopPointCommandCfg"

    def __init__(self, cfg: "StopPointCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.platform = env.scene[cfg.platform_name]
        self.platform_body_ids, _ = self.platform.find_bodies("moving_platform")
        self.is_at_point = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_holding = self.is_at_point.clone()

    @property
    def stop_point_w(self) -> torch.Tensor:
        """World (x, y) where the pelvis should stop, for every environment."""
        body = self.platform_body_ids[0]
        point = self.platform.data.body_link_pos_w[:, body, :2].clone()
        point[:, 0] -= self.cfg.platform_half_length_m + self.cfg.standoff_m
        return point

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        # Nothing is random here. Start each episode standing.
        self.vel_command_b[env_ids] = 0.0
        self.is_at_point[env_ids] = False
        self.is_holding[env_ids] = False

    def _update_command(self) -> None:
        yaw = self.robot.data.heading_w
        offset_w = self.stop_point_w - self.robot.data.root_link_pos_w[:, :2]

        # Rotate the world offset into the robot's own frame.
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        offset = torch.stack(
            [
                cos * offset_w[:, 0] + sin * offset_w[:, 1],
                -sin * offset_w[:, 0] + cos * offset_w[:, 1],
            ],
            dim=1,
        )
        # The robot should end up facing +X.
        self.vel_command_b[:], self.is_at_point, self.is_holding = steer(
            self.cfg, offset, wrap_to_pi(-yaw), self.is_at_point, self.is_holding
        )


@dataclass(kw_only=True)
class StopPointCommandCfg(UniformVelocityCommandCfg):
    platform_name: str = "moving_platform"
    platform_half_length_m: float = 0.75
    standoff_m: float = 0.30
    """Distance from the pelvis to the platform's near edge when stopped."""

    stop_radius_m: float = 0.05
    resume_radius_m: float = 0.15
    position_gain: float = 1.0
    min_speed_mps: float = 0.2
    max_speed_mps: float = 0.5
    yaw_gain: float = 1.0
    max_yaw_rate_radps: float = 0.5
    min_turn_rate_radps: float = 0.3
    stop_yaw_rad: float = 0.05
    resume_yaw_rad: float = 0.14

    def build(self, env: ManagerBasedRlEnv) -> StopPointCommand:
        return StopPointCommand(self, env)
