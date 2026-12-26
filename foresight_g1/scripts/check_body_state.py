"""Compare what the G1 works out about its own movement with the exact values.

    python -m foresight_g1.scripts.check_body_state

Robots step onto platforms at several speeds and ride them. The newest trained
model controls them as before. The estimate only watches.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from mjlab.utils.torch import configure_torch_backends

from foresight_g1.environments.dynamic_playground.events import (
    move_platforms_at_speeds,
)
from foresight_g1.environments.dynamic_playground.step_up import (
    FOOT_DOWN_FORCE_N,
    platform_velocity_under,
)
from foresight_g1.scripts.check_step_up import load_actor
from foresight_g1.scripts.train_step_up import TASK_ID, newest_model
from foresight_g1.sensors.body_state import FOOT_BODIES, BodyStateEstimator
from foresight_g1.sensors.g1_sensors import add_g1_sensors
from foresight_g1.sensors.readings import SensorReadings

SPEEDS_MPS = (0.0, 0.4, 0.8, 1.2)
AMPLITUDE_M = 0.75
# The robot lands from its starting pose in this time.
SETTLE_TIME_S = 0.5
# A robot that is about to fall slides and tumbles, so leave that part out.
BEFORE_FALL_S = 1.0

# Good enough to correct camera and LiDAR data that is about 0.1 s old.
LIMITS = {
    "tilt": 3.0,
    "heading": 5.0,
    "speed": 0.15,
    "contact": 90.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, help="default: newest trained model")
    parser.add_argument("--robots-per-speed", type=int, default=50)
    parser.add_argument("--seconds", type=float, default=16.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    args.model = args.model or newest_model()
    if args.model is None or not args.model.exists():
        parser.error(f"model not found: {args.model}")
    return args


def heading_of(quat: torch.Tensor) -> torch.Tensor:
    forward = quat_apply(quat, quat.new_tensor([[1.0, 0.0, 0.0]]).expand(len(quat), 3))
    return torch.atan2(forward[:, 1], forward[:, 0])


def rms(values: torch.Tensor) -> float:
    return values.square().mean().sqrt().item() if values.numel() else float("nan")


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
    # Only the body sensors are needed here.
    add_g1_sensors(env_cfg, depth_height_px=0, colour_height_px=0, lidar_points=0)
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
    feet = robot.find_bodies(FOOT_BODIES, preserve_order=True)[0]
    estimator = BodyStateEstimator(simulation, SensorReadings(simulation))
    start_heading = heading_of(robot.data.root_link_quat_w)
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=device)
    up = torch.tensor([[0.0, 0.0, 1.0]], device=device).expand(env.num_envs, 3)

    records = {name: [] for name in ("tilt", "heading", "speed", "contact", "counts")}
    observations = env.get_observations()
    with torch.no_grad():
        for step in range(round(args.seconds / simulation.step_dt)):
            observations, _, dones, _ = env.step(policy(observations))
            was_reset = dones.bool()
            alive &= ~was_reset
            state = estimator.update(was_reset)
            if step * simulation.step_dt < SETTLE_TIME_S:
                continue

            quat = robot.data.root_link_quat_w
            true_up = quat_apply_inverse(quat, up)
            cosine = (true_up * quat_apply_inverse(state.quat, up)).sum(dim=-1)
            tilt = torch.rad2deg(torch.arccos(cosine.clamp(-1.0, 1.0)))
            turned = heading_of(quat) - start_heading - heading_of(state.quat)
            turned = torch.atan2(torch.sin(turned), torch.cos(turned))

            # Compare speeds in the pelvis frame, so heading drift does not count.
            force = simulation.scene["feet_ground_contact"].data.force
            true_down = force[..., 2].abs().view(env.num_envs, 2) > FOOT_DOWN_FORCE_N
            under = platform_velocity_under(
                simulation, robot.data.body_link_pos_w[:, feet, :2]
            )
            count = true_down.sum(dim=1, keepdim=True)
            support = (under * true_down[..., None]).sum(1) / count.clamp(min=1)
            same_support = (under[:, 0] - under[:, 1]).norm(dim=-1) < 0.05
            true_speed = quat_apply_inverse(
                quat, robot.data.root_link_lin_vel_w - support
            )
            speed = quat_apply_inverse(state.quat, state.velocity)

            records["tilt"].append(tilt)
            records["heading"].append(torch.rad2deg(turned).abs())
            records["speed"].append((speed - true_speed)[:, :2].norm(dim=-1))
            records["contact"].append((state.foot_down == true_down).float().mean(1))
            records["counts"].append(
                torch.stack([alive, alive & (count[:, 0] > 0) & same_support])
            )

    data = {name: torch.stack(values) for name, values in records.items()}
    is_alive, has_support = data["counts"][:, 0], data["counts"][:, 1]
    still_up = is_alive[-1].clone()
    margin = round(BEFORE_FALL_S / simulation.step_dt)
    is_alive[:-margin] &= is_alive[margin:].clone()
    is_alive[-margin:] &= still_up
    has_support &= is_alive
    print(f"\nModel: {args.model}")
    print(f"{args.robots_per_speed} robots per platform speed, {args.seconds:g} s\n")
    print("Average error of the robot's own estimate")
    columns = ("fell", 6), ("tilt", 8), ("heading*", 10), ("speed", 11), ("feet", 8)
    print("Platform".rjust(9) + "".join(name.rjust(width) for name, width in columns))
    worst = dict.fromkeys(LIMITS, 0.0) | {"contact": 100.0}
    for index, platform_speed in enumerate(SPEEDS_MPS):
        start = index * args.robots_per_speed
        group = slice(start, start + args.robots_per_speed)
        valid, supported = is_alive[:, group], has_support[:, group]
        if not valid.any():
            print(f"{platform_speed:>5.1f} m/s   all robots fell")
            continue
        row = {
            "tilt": rms(data["tilt"][:, group][valid]),
            "heading": rms(data["heading"][-1, group][valid[-1]]),
            "speed": rms(data["speed"][:, group][supported]),
            "contact": 100 * data["contact"][:, group][valid].mean().item(),
        }
        for name, value in row.items():
            pick = min if name == "contact" else max
            worst[name] = pick(worst[name], value)
        fell = int((~still_up[group]).sum())
        print(
            f"{platform_speed:>5.1f} m/s{fell:>5}{row['tilt']:>6.1f}°"
            f"{row['heading']:>8.1f}°{row['speed']:>8.2f} m/s{row['contact']:>7.1f}%"
        )
    print("* at the end of the run")
    print("feet: how often the robot knows correctly whether a foot is down\n")
    for name, limit in LIMITS.items():
        passed = worst[name] >= limit if name == "contact" else worst[name] <= limit
        print(f"  {name:<8} {'PASS' if passed else 'FAIL'}")
    env.close()


if __name__ == "__main__":
    main()
