"""Dynamic Playground event functions."""

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def move_platform_sinusoidal(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    amplitude_m: float,
    period_s: float,
    ramp_s: float = 0.0,
) -> None:
    """Slide the platform sinusoidally along the world Y axis.

    Position and velocity are both written, so contacts see the platform's
    true surface speed. With `ramp_s`, the motion builds up from standstill.
    """

    del env_ids

    # Simulation time in seconds.
    t = env.common_step_counter * env.step_dt

    # y(t) = A * r(t) * sin(w*t), with r(t) rising from 0 to 1 over ramp_s.
    w = 2.0 * math.pi / period_s
    ramping = t < ramp_s
    ramp = t / ramp_s if ramping else 1.0
    ramp_rate = 1.0 / ramp_s if ramping else 0.0
    y = amplitude_m * ramp * math.sin(w * t)
    y_velocity = amplitude_m * (
        ramp_rate * math.sin(w * t) + ramp * w * math.cos(w * t)
    )

    shape = (env.num_envs, 1)
    env.scene[asset_cfg.name].write_joint_state_to_sim(
        torch.full(shape, y, device=env.device),
        torch.full(shape, y_velocity, device=env.device),
    )


def move_platforms_at_speeds(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    amplitude_m: float,
    peak_speeds_mps: tuple[float, ...],
) -> None:
    """Slide the platforms sinusoidally along Y, at a different speed per group.

    The robots are split into one equal group per speed. Within a group every
    platform is at a different point of its motion, so G1 meets it moving left,
    moving right and turning around.
    """

    del env_ids

    time_s = torch.full(
        (env.num_envs, 1), env.common_step_counter * env.step_dt, device=env.device
    )
    y, y_velocity = platform_motion_at(time_s, amplitude_m, peak_speeds_mps)
    env.scene[asset_cfg.name].write_joint_state_to_sim(y, y_velocity)


def platform_motion_at(
    time_s: torch.Tensor, amplitude_m: float, peak_speeds_mps: tuple[float, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Position and speed along Y in `move_platforms_at_speeds`.

    `time_s` is (robots, times), and so are both results.
    """
    num_robots, device = len(time_s), time_s.device
    index = torch.arange(num_robots, device=device)
    group = index * len(peak_speeds_mps) // num_robots
    peak_speed = torch.tensor(peak_speeds_mps, device=device)[group, None]

    # Steps of the golden ratio spread the phases evenly for any group size.
    phase = 2.0 * math.pi * ((index * 0.618034) % 1.0)[:, None]
    angle = peak_speed / amplitude_m * time_s + phase

    # Still platforms stay centred.
    y = torch.where(peak_speed > 0.0, amplitude_m * torch.sin(angle), 0.0)
    return y, peak_speed * torch.cos(angle)
