"""Compare a reactive G1 with one that predicts where the platform will be.

    python -m foresight_g1.scripts.check_prediction
    python -m foresight_g1.scripts.check_prediction --speeds 1.2 --robots-per-speed 200

The same trained model runs every time, on the G1's own sensors only. The robots, their
starts and the platforms are the same too. Only what G1 aims for differs:

- reactive: where the platform is now
- constant speed: where it will be if it keeps its present speed
- predictive: where it will be according to the rhythm that G1 has watched
- exact future: where it will really be, which only the simulator knows

The last one shows how much a perfect prediction could help. Nothing is trained. Results
go to logs/prediction_check/.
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
from foresight_g1.sensors.boarding import AIMS
from foresight_g1.sensors.g1_sensors import add_g1_sensors
from foresight_g1.sensors.sensor_policy import SensorPolicy

SPEEDS_MPS = (0.8, 1.2, 1.6, 2.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, help="default: newest trained model")
    parser.add_argument("--robots-per-speed", type=int, default=100)
    parser.add_argument(
        "--speeds", type=float, nargs="+", default=SPEEDS_MPS, metavar="MPS"
    )
    parser.add_argument(
        "--amplitude",
        type=float,
        default=0.75,
        metavar="M",
        help="how far the platform slides to each side",
    )
    parser.add_argument("--aims", nargs="+", choices=AIMS, default=AIMS)
    # Longer than in the other checks, because watching the platform takes time.
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "logs" / "prediction_check"
    )
    args = parser.parse_args()
    if args.seconds <= RIDE_TIME_S:
        parser.error(f"--seconds must be more than {RIDE_TIME_S}")
    if min(args.speeds) < 0.0 or args.amplitude <= 0.0:
        parser.error("speeds cannot be negative, and --amplitude must be positive")
    args.model = args.model or newest_model()
    if args.model is None or not args.model.exists():
        parser.error(f"model not found: {args.model}")
    return args


def print_report(results: dict[str, list[dict]], args: argparse.Namespace) -> None:
    print(f"\nModel: {args.model}")
    print_table(results, args)


def print_table(results: dict[str, list[dict]], args: argparse.Namespace) -> None:
    """One line per platform speed and version. `args` holds the test's settings."""
    print(
        f"{args.robots_per_speed} robots per line, own sensors only, "
        f"{args.seconds:g} s, sliding {args.amplitude:g} m to each side"
    )
    print(
        f"\n{'':<16}{'rode it':>9}{'missed':>9}{'fell':>9}{'fell':>9}"
        f"{'time to':>10}{'platform speed':>16}"
    )
    print(
        f"{'':<34}{'stepping':>9}{'riding':>9}{'centre':>10}{'at first step':>16}"
    )
    for index, speed in enumerate(args.speeds):
        print(f"{speed:g} m/s")
        for aim, rows in results.items():
            row = rows[index]
            counts = (
                row["rode"],
                row["off_centre"] + row["never_reached"],
                row["fell_stepping_up"],
                row["fell_riding"],
            )
            line = f"  {aim:<14}" + "".join(
                f"{100 * count / args.robots_per_speed:>8.0f}%" for count in counts
            )
            for key, unit, width in (
                ("reached_centre_s", "s", 10),
                ("first_step_platform_speed_mps", "m/s", 16),
            ):
                value = "-" if row[key] is None else f"{row[key]:.1f} {unit}"
                line += value.rjust(width)
            print(line)
    print(f"\nrode it: near the platform's centre for the whole final {RIDE_TIME_S:g} s")
    print("missed: stayed up, but too far from the centre or never on the platform")
    print("time to centre: middle value of the robots that rode it")


def main() -> None:
    args = parse_args()
    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env_cfg = load_env_cfg(TASK_ID, play=True)
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = len(args.speeds) * args.robots_per_speed
    env_cfg.commands["twist"].flat_fraction = 0.0
    env_cfg.episode_length_s = args.seconds + 1.0
    motion = env_cfg.events["move_platform"]
    motion.func = move_platforms_at_speeds
    motion.params = {
        "asset_cfg": motion.params["asset_cfg"],
        "amplitude_m": args.amplitude,
        "peak_speeds_mps": tuple(args.speeds),
    }
    # Nothing here uses the colour camera, so keep its image tiny.
    add_g1_sensors(env_cfg, depth_height_px=36, colour_height_px=4, lidar_points=2000)
    agent_cfg = load_rl_cfg(TASK_ID)
    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg=env_cfg, device=device),
        clip_actions=agent_cfg.clip_actions,
    )
    runner = load_runner_cls(TASK_ID)(env, asdict(agent_cfg), device=device)
    load_actor(runner, args.model, device)
    policy = runner.get_inference_policy(device=device)

    results = {}
    for aim in args.aims:
        print(f"Running: {aim}")
        # The same robots, starts, platforms and sensor errors every time.
        env.unwrapped.common_step_counter = 0
        env.unwrapped.reset(seed=args.seed)
        sensor_policy = SensorPolicy(env, policy, aim)

        def act(observations) -> torch.Tensor:
            # This runs before every step, so new measurements are due.
            sensor_policy.update(env.unwrapped.episode_length_buf == 0)
            return sensor_policy(observations)

        results[aim] = run_model(env, act, args)
    print_report(results, args)

    run_dir = args.output / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "model": str(args.model),
        "seed": args.seed,
        "robots_per_speed": args.robots_per_speed,
        "amplitude_m": args.amplitude,
        "seconds": args.seconds,
        "results": results,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved to {run_dir}")
    env.close()


if __name__ == "__main__":
    main()
