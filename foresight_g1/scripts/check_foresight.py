"""Compare the two models of `train_foresight` on the same platforms.

    python -m foresight_g1.scripts.check_foresight

It takes the newest predictive and the newest reactive model. The robots, their starts,
the platforms and the sensor errors are the same for both, and both run on the G1's own
sensors only. The model that both started from runs too, as "before". Results go to
logs/foresight_check/.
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
from foresight_g1.scripts.check_prediction import SPEEDS_MPS, print_table
from foresight_g1.scripts.check_step_up import load_actor
from foresight_g1.scripts.train_step_up import TASK_ID, newest_model
from foresight_g1.sensors.g1_sensors import add_g1_sensors
from foresight_g1.sensors.sensor_policy import SensorPolicy, add_platform_ahead


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for version, folder in (
        ("before", "sensor_step_up"),
        ("reactive", "foresight_reactive"),
        ("predictive", "foresight_predictive"),
    ):
        parser.add_argument(
            f"--{version}", type=Path, default=newest_model(folder), metavar="MODEL"
        )
    parser.add_argument("--robots-per-speed", type=int, default=200)
    parser.add_argument(
        "--speeds", type=float, nargs="+", default=SPEEDS_MPS, metavar="MPS"
    )
    parser.add_argument("--amplitude", type=float, default=0.75, metavar="M")
    parser.add_argument("--seconds", type=float, default=16.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "logs" / "foresight_check"
    )
    args = parser.parse_args()
    if args.seconds <= RIDE_TIME_S:
        parser.error(f"--seconds must be more than {RIDE_TIME_S}")
    if min(args.speeds) < 0.0 or args.amplitude <= 0.0:
        parser.error("speeds cannot be negative, and --amplitude must be positive")
    args.models = {
        version: path
        for version in ("before", "reactive", "predictive")
        if (path := getattr(args, version)) is not None
    }
    if not args.models:
        parser.error("no trained models in logs")
    for path in args.models.values():
        if not path.exists():
            parser.error(f"model not found: {path}")
    return args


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
    # The same sensors as in training.
    add_g1_sensors(env_cfg, depth_height_px=36, colour_height_px=4, lidar_points=2000)
    add_platform_ahead(env_cfg)
    agent_cfg = load_rl_cfg(TASK_ID)
    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg=env_cfg, device=device),
        clip_actions=agent_cfg.clip_actions,
    )
    runner = load_runner_cls(TASK_ID)(env, asdict(agent_cfg), device=device)

    results = {}
    for version, path in args.models.items():
        print(f"Running: {version}")
        load_actor(runner, path, device)
        model = runner.get_inference_policy(device=device)
        # The same robots, starts, platforms and sensor errors every time.
        env.unwrapped.common_step_counter = 0
        env.unwrapped.reset(seed=args.seed)
        # The first model ignores the new inputs, so their content does not matter.
        policy = SensorPolicy(env, model, foresight=version == "predictive")

        def act(observations) -> torch.Tensor:
            # This runs before every step, so new measurements are due.
            policy.update(env.unwrapped.episode_length_buf == 0)
            return policy(observations)

        results[version] = run_model(env, act, args)

    print()
    for version, path in args.models.items():
        print(f"{version}: {path}")
    print_table(results, args)

    run_dir = args.output / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "models": {version: str(path) for version, path in args.models.items()},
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
