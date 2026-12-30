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


# Irregular platforms, to see how much G1 depends on a steady rhythm.
MOTIONS = ("steady", "drifting", "mixed", "random")


def move_platforms_irregularly(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    amplitude_m: float,
    peak_speeds_mps: tuple[float, ...],
    motion: str,
) -> None:
    """Like `move_platforms_at_speeds`, with one of `MOTIONS`.

    - steady: one rhythm that never changes
    - drifting: one rhythm that keeps getting faster and slower
    - mixed: two rhythms at once, like a boat on waves
    - random: turns at random places and pauses there for a random time

    None slides further than `amplitude_m` or faster than its peak speed.
    """
    del env_ids
    time_s = torch.full(
        (env.num_envs, 1), env.common_step_counter * env.step_dt, device=env.device
    )
    position_at = {
        "steady": platform_motion_at,
        "drifting": _drifting_motion_at,
        "mixed": _mixed_motion_at,
        "random": _random_motion_at,
    }[motion]
    y, y_velocity = position_at(time_s, amplitude_m, peak_speeds_mps)
    env.scene[asset_cfg.name].write_joint_state_to_sim(y, y_velocity)


def _speeds_and_random(
    num_robots: int, peak_speeds_mps: tuple[float, ...], count: int, device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every robot's peak speed, and `count` numbers from 0 to 1 that never change.

    The numbers are the same in every speed group.
    """
    group = torch.arange(num_robots, device=device) * len(peak_speeds_mps) // num_robots
    speed = torch.tensor(peak_speeds_mps, device=device)[group, None]
    per_group = math.ceil(num_robots / len(peak_speeds_mps))
    generator = torch.Generator().manual_seed(0)
    numbers = torch.rand(per_group, count, generator=generator)
    numbers = numbers.repeat(len(peak_speeds_mps), 1)[:num_robots].to(device)
    return speed, numbers


def _drifting_motion_at(
    time_s: torch.Tensor, amplitude_m: float, peak_speeds_mps: tuple[float, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    # The rhythm changes by a third up and down, over about ten seconds.
    change, change_rate = 1.0 / 3.0, 2.0 * math.pi / 10.0
    speed, numbers = _speeds_and_random(len(time_s), peak_speeds_mps, 2, time_s.device)
    phase, change_phase = (2.0 * math.pi * numbers).split(1, dim=1)
    rate = speed / amplitude_m / (1.0 + change)
    drift = change_rate * time_s + change_phase
    angle = rate * (time_s - change / change_rate * drift.cos()) + phase
    y = amplitude_m * angle.sin()
    y_velocity = amplitude_m * angle.cos() * rate * (1.0 + change * drift.sin())
    return torch.where(speed > 0.0, y, 0.0), y_velocity


def _mixed_motion_at(
    time_s: torch.Tensor, amplitude_m: float, peak_speeds_mps: tuple[float, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    # The golden ratio between the rhythms means that the motion never repeats.
    shares, rates = (0.6, 0.4), (1.0, 1.618034)
    speed, numbers = _speeds_and_random(len(time_s), peak_speeds_mps, 2, time_s.device)
    base = speed / amplitude_m / sum(a * b for a, b in zip(shares, rates))
    y = y_velocity = 0.0
    for share, rate, number in zip(shares, rates, numbers.split(1, dim=1)):
        angle = base * rate * time_s + 2.0 * math.pi * number
        y = y + amplitude_m * share * angle.sin()
        y_velocity = y_velocity + amplitude_m * share * base * rate * angle.cos()
    return torch.where(speed > 0.0, y, 0.0), y_velocity


def _random_motion_at(
    time_s: torch.Tensor, amplitude_m: float, peak_speeds_mps: tuple[float, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    # Enough turns for a minute at 2 m/s.
    turns, longest_pause_s = 100, 0.6
    speed, numbers = _speeds_and_random(
        len(time_s), peak_speeds_mps, 2 * turns, time_s.device
    )
    place, pause = numbers.split(turns, dim=1)
    # The turning points alternate between the sides, half way out or further. Half of
    # the platforms start on the other side.
    side = torch.ones_like(place)
    side[:, 1::2] = -1.0
    side[::2] *= -1.0
    place = side * amplitude_m * (0.5 + 0.5 * place)
    distance = place.diff(dim=1)
    # Between them the speed rises to its peak and falls back to zero.
    slide_s = 0.5 * math.pi * distance.abs() / speed.clamp(min=1.0e-6)
    end_s = (slide_s + longest_pause_s * pause[:, 1:]).cumsum(dim=1)
    now = torch.searchsorted(end_s, time_s.contiguous(), right=True)
    now = now.clamp(max=turns - 2)
    start_s = torch.where(now > 0, end_s.gather(1, (now - 1).clamp(min=0)), 0.0)
    slide_s, distance = slide_s.gather(1, now), distance.gather(1, now)
    done = ((time_s - start_s) / slide_s).clamp(0.0, 1.0)
    y = place.gather(1, now) + 0.5 * distance * (1.0 - (math.pi * done).cos())
    y_velocity = 0.5 * distance * math.pi / slide_s * (math.pi * done).sin()
    is_moving = speed > 0.0
    return torch.where(is_moving, y, 0.0), torch.where(is_moving, y_velocity, 0.0)
