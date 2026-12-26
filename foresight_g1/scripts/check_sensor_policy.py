"""Compare a trained model on exact simulator values and on the G1's own sensors.

    python -m foresight_g1.scripts.check_sensor_policy
    python -m foresight_g1.scripts.check_sensor_policy --find-cause 1.2

The same model runs in both groups, and nothing is trained. One group gets its
inputs straight from the simulator, as in training. The other only gets what its
IMU, joint encoders, depth camera and LiDAR tell it.

`--find-cause` shows which input is to blame at one platform speed. Each group uses
the sensors, except for one kind of input that stays exact. If that helps a lot, the
sensor version of that input causes the failures.
"""

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

from foresight_g1.environments.dynamic_playground.events import (
    move_platforms_at_speeds,
)
from foresight_g1.scripts.check_approach import PROJECT_ROOT
from foresight_g1.scripts.check_moving_step_up import RIDE_TIME_S, run_model
from foresight_g1.scripts.check_step_up import load_actor
from foresight_g1.scripts.train_step_up import TASK_ID, newest_model
from foresight_g1.sensors.g1_sensors import add_g1_sensors
from foresight_g1.sensors.sensor_policy import INPUTS, SensorPolicy

SPEEDS_MPS = (0.0, 0.4, 0.8, 1.2)
AMPLITUDE_M = 0.75

# The step rhythm stops and starts with the steering, so they belong together.
STEERING = ("command", "phase")
CAUSES = {
    "everything exact": INPUTS,
    "sensors only": (),
    "exact steering": STEERING,
    "exact ground heights": ("ground_heights",),
    "exact steering + heights": (*STEERING, "ground_heights"),
    "exact tilt and turning": ("base_ang_vel", "projected_gravity"),
    "exact joints": ("joint_pos", "joint_vel"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, help="default: newest trained model")
    parser.add_argument("--robots-per-speed", type=int, default=100)
    parser.add_argument(
        "--find-cause", type=float, metavar="MPS", help="test the inputs one by one"
    )
    parser.add_argument("--seconds", type=float, default=16.0)
    parser.add_argument("--camera-height", type=int, default=36, metavar="PX")
    parser.add_argument("--lidar-points", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "logs" / "sensor_policy_check"
    )
    args = parser.parse_args()
    if args.seconds <= RIDE_TIME_S:
        parser.error(f"--seconds must be more than {RIDE_TIME_S}")
    args.model = args.model or newest_model()
    if args.model is None or not args.model.exists():
        parser.error(f"model not found: {args.model}")
    return args


def print_report(exact: list[dict], sensors: list[dict], args) -> None:
    print(f"\nModel: {args.model}")
    print(f"{args.robots_per_speed} robots per speed and group, {args.seconds:g} s\n")
    print(f"{'':<11}{'exact simulator values':^28}{'own sensors only':^28}")
    columns = "".join(name.rjust(9) for name in ("rode it", "missed", "fell"))
    print(f"{'Platform':<11}{columns} {columns}")
    for index, speed in enumerate(SPEEDS_MPS):
        line = f"{speed:.1f} m/s".ljust(11)
        for row in (exact[index], sensors[index]):
            fell = row["fell_stepping_up"] + row["fell_riding"]
            missed = row["off_centre"] + row["never_reached"]
            line += "".join(
                f"{100 * count / args.robots_per_speed:>8.0f}%"
                for count in (row["rode"], missed, fell)
            )
            line += " "
        print(line.rstrip())
    print(f"rode it: near the platform's centre for the whole final {RIDE_TIME_S:g} s")
    print("missed: stayed up, but too far from the centre or never on the platform")

    count = len(SPEEDS_MPS) * args.robots_per_speed
    total = {
        name: 100 * sum(row["rode"] for row in rows) / count
        for name, rows in (("exact", exact), ("sensors", sensors))
    }
    print(
        f"\nRode it overall: {total['exact']:.0f}% with exact values, "
        f"{total['sensors']:.0f}% with sensors only"
    )


def print_causes(rows: list[dict], args) -> None:
    print(f"\nModel: {args.model}")
    print(
        f"{args.robots_per_speed} robots per group, platform at "
        f"{args.find_cause:g} m/s, {args.seconds:g} s\n"
    )
    names = ("rode it", "missed", "fell")
    print(" " * 26 + "".join(name.rjust(9) for name in names))
    for name, row in zip(CAUSES, rows):
        fell = row["fell_stepping_up"] + row["fell_riding"]
        missed = row["off_centre"] + row["never_reached"]
        print(
            name.ljust(26)
            + "".join(
                f"{100 * count / args.robots_per_speed:>8.0f}%"
                for count in (row["rode"], missed, fell)
            )
        )


def main() -> None:
    args = parse_args()
    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.find_cause is None:
        # Every speed appears twice: first with exact values, then with sensors.
        args.speeds = SPEEDS_MPS * 2
        exact_inputs = [INPUTS] * len(SPEEDS_MPS) + [()] * len(SPEEDS_MPS)
    else:
        args.speeds = (args.find_cause,) * len(CAUSES)
        exact_inputs = list(CAUSES.values())
    env_cfg = load_env_cfg(TASK_ID, play=True)
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = len(args.speeds) * args.robots_per_speed
    env_cfg.commands["twist"].flat_fraction = 0.0
    env_cfg.episode_length_s = args.seconds + 1.0
    motion = env_cfg.events["move_platform"]
    motion.func = move_platforms_at_speeds
    motion.params = {
        "asset_cfg": motion.params["asset_cfg"],
        "amplitude_m": AMPLITUDE_M,
        "peak_speeds_mps": args.speeds,
    }
    args.amplitude = AMPLITUDE_M
    # Nothing here uses the colour camera, so keep its image tiny.
    add_g1_sensors(env_cfg, args.camera_height, 4, args.lidar_points)
    agent_cfg = load_rl_cfg(TASK_ID)
    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg=env_cfg, device=device),
        clip_actions=agent_cfg.clip_actions,
    )
    runner = load_runner_cls(TASK_ID)(env, asdict(agent_cfg), device=device)
    load_actor(runner, args.model, device)

    sensor_policy = SensorPolicy(env, runner.get_inference_policy(device=device))
    group = torch.arange(env.num_envs, device=device) // args.robots_per_speed
    for index, names in enumerate(exact_inputs):
        sensor_policy.keep_exact(group == index, names)

    def policy(observations) -> torch.Tensor:
        # This runs before every step, so new measurements are due.
        sensor_policy.update(env.unwrapped.episode_length_buf == 0)
        return sensor_policy(observations)

    rows = run_model(env, policy, args)
    if args.find_cause is None:
        exact, sensors = rows[: len(SPEEDS_MPS)], rows[len(SPEEDS_MPS) :]
        print_report(exact, sensors, args)
        results = {"exact_values": exact, "own_sensors": sensors}
    else:
        print_causes(rows, args)
        results = dict(zip(CAUSES, rows))

    run_dir = args.output / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "model": str(args.model),
        "seed": args.seed,
        "robots_per_speed": args.robots_per_speed,
        "seconds": args.seconds,
        **results,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved to {run_dir}")
    env.close()


if __name__ == "__main__":
    main()
