"""Compare where the G1 believes the platform is with where it really is.

    python -m foresight_g1.scripts.check_platform_tracker

The robot sees the platform only through its late and noisy camera and LiDAR. The
newest trained model controls it as before. The tracker only watches.
"""

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

from foresight_g1.environments.dynamic_playground.events import (
    move_platforms_at_speeds,
)
from foresight_g1.scripts.check_body_state import BEFORE_FALL_S, heading_of, rms
from foresight_g1.scripts.check_step_up import load_actor
from foresight_g1.scripts.train_step_up import TASK_ID, newest_model
from foresight_g1.sensors.body_state import BodyStateEstimator
from foresight_g1.sensors.g1_sensors import add_g1_sensors
from foresight_g1.sensors.platform_tracker import PlatformTracker
from foresight_g1.sensors.readings import SensorReadings

SPEEDS_MPS = (0.0, 0.4, 0.8, 1.2)
AMPLITUDE_M = 0.75
TRUE_HEIGHT_CM = 10.0
# The first LiDAR scans take this long to arrive and settle.
SETTLE_TIME_S = 0.5

LIMITS = {
    "found": ("found within 0.5 s", 99.0),
    "walking": ("position while walking up", 6.0),
    "riding": ("position while riding", 8.0),
    "height": ("height", 1.5),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, help="default: newest trained model")
    parser.add_argument("--robots-per-speed", type=int, default=50)
    parser.add_argument("--seconds", type=float, default=16.0)
    parser.add_argument("--camera-height", type=int, default=36, metavar="PX")
    parser.add_argument("--lidar-points", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    args.model = args.model or newest_model()
    if args.model is None or not args.model.exists():
        parser.error(f"model not found: {args.model}")
    return args


def turn_by(vectors: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Turn (robots, 2) vectors into a frame that is itself turned by `angle`."""
    cosine, sine = angle.cos(), angle.sin()
    x, y = vectors.unbind(dim=-1)
    return torch.stack([cosine * x + sine * y, cosine * y - sine * x], dim=-1)


def main() -> None:
    args = parse_args()
    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env_cfg = load_env_cfg(TASK_ID, play=True)
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = len(SPEEDS_MPS) * args.robots_per_speed
    env_cfg.commands["twist"].flat_fraction = 0.0
    env_cfg.episode_length_s = args.seconds + 1.0
    motion = env_cfg.events["move_platform"]
    motion.func = move_platforms_at_speeds
    motion.params = {
        "asset_cfg": motion.params["asset_cfg"],
        "amplitude_m": AMPLITUDE_M,
        "peak_speeds_mps": SPEEDS_MPS,
    }
    # The tracker does not use the colour camera, so keep its image tiny.
    add_g1_sensors(env_cfg, args.camera_height, 4, args.lidar_points)
    agent_cfg = load_rl_cfg(TASK_ID)
    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg=env_cfg, device=device),
        clip_actions=agent_cfg.clip_actions,
    )
    runner = load_runner_cls(TASK_ID)(env, asdict(agent_cfg), device=device)
    load_actor(runner, args.model, device)
    policy = runner.get_inference_policy(device=device)

    simulation = env.unwrapped
    robot = simulation.scene["robot"]
    command = simulation.command_manager.get_term("twist")
    platform, platform_body = command.platform, command.platform_body_ids[0]
    readings = SensorReadings(simulation)
    body = BodyStateEstimator(simulation, readings)
    tracker = PlatformTracker(simulation, readings, body)
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=device)

    names = ("alive", "found", "on_board", "error", "late_error", "speed", "height")
    records = {name: [] for name in names}
    observations = env.get_observations()
    with torch.no_grad():
        for _ in range(round(args.seconds / simulation.step_dt)):
            observations, _, dones, _ = env.step(policy(observations))
            was_reset = dones.bool()
            alive &= ~was_reset
            readings.update(was_reset)
            state = body.update(was_reset)
            estimate = tracker.update(was_reset)

            # Compare in the robot's own directions, so heading drift does not count.
            true_heading = heading_of(robot.data.root_link_quat_w)
            pelvis = robot.data.root_link_pos_w[:, :2]
            centre = platform.data.body_link_pos_w[:, platform_body, :2]
            true_offset = turn_by(centre - pelvis, true_heading)
            true_speed = platform.data.body_link_lin_vel_w[:, platform_body, :2]
            heading = heading_of(state.quat)
            offset = turn_by(estimate.centre, heading)
            late_offset = turn_by(tracker.centre_at_last_image(), heading)
            speed = turn_by(estimate.velocity, heading)

            records["alive"].append(alive.clone())
            records["found"].append(estimate.found.clone())
            records["on_board"].append(estimate.on_board.clone())
            records["error"].append(100 * (offset - true_offset).norm(dim=-1))
            records["late_error"].append(100 * (late_offset - true_offset).norm(dim=-1))
            records["speed"].append(
                (speed - turn_by(true_speed, true_heading)).norm(dim=-1)
            )
            records["height"].append(100 * estimate.height - TRUE_HEIGHT_CM)

    data = {name: torch.stack(values) for name, values in records.items()}
    settled = round(SETTLE_TIME_S / simulation.step_dt)
    still_up = data["alive"][-1].clone()
    margin = round(BEFORE_FALL_S / simulation.step_dt)
    counts = data["alive"].clone()
    counts[:-margin] &= data["alive"][margin:]
    counts[-margin:] &= still_up
    counts &= data["found"]
    counts[:settled] = False
    walking, riding = counts & ~data["on_board"], counts & data["on_board"]

    print(f"\nModel: {args.model}")
    print(f"{args.robots_per_speed} robots per platform speed, {args.seconds:g} s\n")
    print("Average error of the robot's own estimate")
    columns = (
        ("fell", 6),
        ("found", 8),
        ("walking up", 12),
        ("no delay fix", 14),
        ("riding", 9),
        ("height", 9),
        ("speed*", 11),
    )
    print("Platform".rjust(9) + "".join(name.rjust(width) for name, width in columns))
    worst = dict.fromkeys(LIMITS, 0.0) | {"found": 100.0}
    for index, platform_speed in enumerate(SPEEDS_MPS):
        start = index * args.robots_per_speed
        group = slice(start, start + args.robots_per_speed)

        def average(name: str, mask: torch.Tensor) -> float:
            return rms(data[name][:, group][mask[:, group]])

        row = {
            "found": 100 * data["found"][settled, group].float().mean().item(),
            "walking": average("error", walking),
            "riding": average("error", riding),
            "height": average("height", counts),
        }
        for name, value in row.items():
            if not math.isnan(value):
                pick = min if name == "found" else max
                worst[name] = pick(worst[name], value)
        print(
            f"{platform_speed:>5.1f} m/s{int((~still_up[group]).sum()):>5}"
            f"{row['found']:>7.0f}%{row['walking']:>9.1f} cm"
            f"{average('late_error', walking):>11.1f} cm{row['riding']:>6.1f} cm"
            f"{row['height']:>6.1f} cm{average('speed', walking):>8.2f} m/s"
        )
    print("no delay fix: error if the robot used each camera image as if it were new")
    print("* the platform's speed, while walking up\n")
    for name, (label, limit) in LIMITS.items():
        passed = worst[name] >= limit if name == "found" else worst[name] <= limit
        print(f"  {label:<27}{'PASS' if passed else 'FAIL'}")
    env.close()


if __name__ == "__main__":
    main()
