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
