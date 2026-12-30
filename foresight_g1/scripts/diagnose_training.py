"""Find out why some versions of `train_foresight` stop riding late in the training.

    python -m foresight_g1.scripts.diagnose_training

It replays the models that were saved during the newest training of every version, on
the training's own platforms and with its own scoring. This shows where G1 ends up and
how many points it gets, under four conditions:

- test: own sensors, as in `check_foresight`
- exact: exact inputs from the simulator instead of the sensors
- exploring: own sensors, plus the random movements that G1 tries out in training
- training: own sensors, random movements, and a push every 5 to 6 seconds

If a later model gets more points in "training" while it rides less, the training did
what the scoring asked for. If it gets fewer points, the training itself went wrong.
Nothing is trained. Results go to logs/training_diagnosis/.
"""

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

from foresight_g1.environments.dynamic_playground.step_up import (
    FOOT_DOWN_FORCE_N,
    standing_on_platform,
)
from foresight_g1.scripts.check_approach import PROJECT_ROOT, strongest_force
from foresight_g1.scripts.check_moving_step_up import RIDE_TIME_S
from foresight_g1.scripts.check_step_up import load_actor
from foresight_g1.scripts.train_foresight import change_cfg
from foresight_g1.scripts.train_moving_step_up import TASK_ID
from foresight_g1.scripts.train_step_up import newest_model
from foresight_g1.sensors.sensor_policy import AHEAD_SOURCES, INPUTS, SensorPolicy

CONDITIONS = ("test", "exact", "exploring", "training")
OUTCOMES = ("rode", "off-centre", "came off", "never on", "fell")
EPISODE_S = 16.0

# What the training logged, and the names in the report.
CURVES = {
    "score": "Train/mean_reward",
    "0.8 m/s": "Curriculum/platform_speed/success_at_0.8_mps",
    "1.2 m/s": "Curriculum/platform_speed/success_at_1.2_mps",
    "1.6 m/s": "Curriculum/platform_speed/success_at_1.6_mps",
    "on platf.": "Episode_Reward/on_platform",
    "fell": "Episode_Termination/fell_over",
    "random": "Policy/mean_std",
    "learn rate": "Loss/learning_rate",
    "value loss": "Loss/value",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for version in AHEAD_SOURCES:
        newest = newest_model(f"foresight_{version}")
        parser.add_argument(
            f"--{version}",
            type=Path,
            default=newest.parent if newest else None,
            metavar="FOLDER",
            help="a training's folder, default: the newest",
        )
    parser.add_argument("--rounds", type=int, nargs="+", default=[300, 400])
    parser.add_argument(
        "--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS
    )
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.8, 1.2, 1.6])
    parser.add_argument("--robots-per-speed", type=int, default=200)
    parser.add_argument("--seconds", type=float, default=EPISODE_S)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "logs" / "training_diagnosis"
    )
    args = parser.parse_args()
    if args.seconds <= RIDE_TIME_S:
        parser.error(f"--seconds must be more than {RIDE_TIME_S}")
    args.runs = {
        version: folder
        for version in AHEAD_SOURCES
        if (folder := getattr(args, version)) is not None
    }
    if not args.runs:
        parser.error("no trained models in logs")
    for folder in args.runs.values():
        for number in args.rounds:
            if not (folder / f"model_{number}.pt").exists():
                parser.error(f"model not found: {folder / f'model_{number}.pt'}")
    return args


def read_curves(folder: Path, every: int = 50) -> list[dict]:
    """What the training logged, as averages over `every` rounds."""
    log = EventAccumulator(str(folder), size_guidance={"scalars": 0})
    log.Reload()
    known = log.Tags()["scalars"]
    rows = {}
    for name, tag in CURVES.items():
        for event in log.Scalars(tag) if tag in known else ():
            row = rows.setdefault(event.step // every, {})
            row.setdefault(name, []).append(event.value)
    return [
        {"from_round": index * every}
        | {name: sum(values) / len(values) for name, values in rows[index].items()}
        for index in sorted(rows)
    ]


def run_episode(env: RslRlVecEnvWrapper, policy, seconds: float) -> dict:
    """One episode for every robot: where it ended up, and the points it got."""
    raw_env = env.unwrapped
    rewards = raw_env.reward_manager
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    reached, rode = ~alive, alive.clone()
    points = torch.zeros(env.num_envs, len(rewards.active_terms), device=env.device)
    on_it_steps = torch.zeros(env.num_envs, device=env.device)
    num_steps = round(seconds / raw_env.step_dt)
    ride_steps = round(RIDE_TIME_S / raw_env.step_dt)

    observations = env.get_observations()
    with torch.no_grad():
        for step in range(num_steps):
            observations, _, dones, _ = env.step(policy(observations))
            # The fall itself still counts. After it the robot starts again.
            points += rewards._step_reward * raw_env.step_dt * alive[:, None]
            alive &= ~dones.bool()
            feet = strongest_force(raw_env.scene["feet_platform_contact"])[..., 2]
            is_on_it = alive & (feet > FOOT_DOWN_FORCE_N).any(dim=1)
            reached |= is_on_it
            if step >= num_steps - ride_steps:
                rode &= standing_on_platform(raw_env)
                on_it_steps += is_on_it

    rode &= alive
    is_on_it = alive & ~rode & (on_it_steps > 0.5 * ride_steps)
    came_off = alive & ~rode & ~is_on_it & reached
    outcomes = (rode, is_on_it, came_off, alive & ~reached, ~alive)
    return {"outcomes": torch.stack(outcomes).cpu(), "points": points.cpu()}


def summarize(episode: dict, speeds: list[float], terms: list[str]) -> list[dict]:
    """One row per platform speed."""
    rows = []
    groups = torch.arange(episode["outcomes"].shape[1]).chunk(len(speeds))
    for speed, group in zip(speeds, groups):
        outcomes, points = episode["outcomes"][:, group], episode["points"][group]
        score = points.sum(dim=1)
        rows.append(
            {
                "peak_speed_mps": speed,
                "score": float(score.mean()),
                "points": dict(zip(terms, points.mean(dim=0).tolist())),
                "share": {
                    name: float(robots.float().mean())
                    for name, robots in zip(OUTCOMES, outcomes)
                },
                "score_of": {
                    name: float(score[robots].mean()) if robots.any() else None
                    for name, robots in zip(OUTCOMES, outcomes)
                },
                "points_of": {
                    name: dict(zip(terms, points[robots].mean(dim=0).tolist()))
                    for name, robots in zip(OUTCOMES, outcomes)
                    if robots.any()
                },
            }
        )
    return rows


def print_curves(version: str, curves: list[dict]) -> None:
    print(f"\n{version}: averages of 50 rounds, from the training's log")
    print(f"{'round':>7}" + "".join(f"{name:>11}" for name in CURVES))
    for row in curves:
        cells = (f"{row[name]:.3g}" if name in row else "-" for name in CURVES)
        print(f"{row['from_round']:>7}" + "".join(f"{cell:>11}" for cell in cells))


def print_results(version: str, results: list[dict], speeds: list[float]) -> None:
    for index, speed in enumerate(speeds):
        print(f"\n{version}, {speed:g} m/s: where G1 ended up, and its average points")
        print(f"{'round':>7}  {'condition':<10}" + "".join(
            f"{name:>12}" for name in OUTCOMES
        ) + f"{'points':>9}")
        for result in results:
            row = result["speeds"][index]
            print(f"{result['round']:>7}  {result['condition']:<10}" + "".join(
                f"{row['share'][name]:>12.0%}" for name in OUTCOMES
            ) + f"{row['score']:>9.1f}")
            print(f"{'':>7}  {'  points':<10}" + "".join(
                f"{'-':>12}" if (score := row["score_of"][name]) is None
                else f"{score:>12.1f}"
                for name in OUTCOMES
            ))


def main() -> None:
    args = parse_args()
    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    # The training's environment, with one fixed speed for every group of robots.
    env_cfg = load_env_cfg(TASK_ID)
    change_cfg(env_cfg)
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = len(args.speeds) * args.robots_per_speed
    twist = env_cfg.commands["twist"]
    twist.flat_fraction = 0.0
    twist.speed_levels_mps = tuple(args.speeds)
    twist.start_speed_level = 0
    env_cfg.curriculum = {}
    # Never cut an episode short during the measurement.
    env_cfg.episode_length_s = args.seconds + 1.0
    agent_cfg = load_rl_cfg(TASK_ID)
    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg=env_cfg, device=device),
        clip_actions=agent_cfg.clip_actions,
    )
    raw_env = env.unwrapped
    runner = load_runner_cls(TASK_ID)(env, asdict(agent_cfg), device=device)

    index = torch.arange(env.num_envs, device=device)
    command = raw_env.command_manager.get_term("twist")
    command.speed_level[:] = index // args.robots_per_speed
    push = raw_env.event_manager.get_term_cfg("push_robot").params
    push_range = push["velocity_range"]

    results = {version: [] for version in args.runs}
    for version, folder in args.runs.items():
        for number in args.rounds:
            load_actor(runner, folder / f"model_{number}.pt", device)
            model = runner.get_inference_policy(device=device)
            for condition in args.conditions:
                print(f"Running: {version}, round {number}, {condition}", flush=True)
                explores = condition in ("exploring", "training")
                push["velocity_range"] = push_range if condition == "training" else {}
                # The same robots, starts, platforms and sensor errors every time.
                raw_env.common_step_counter = 0
                raw_env.reset(seed=args.seed)
                sensors = SensorPolicy(env, model, ahead=version)
                if condition == "exact":
                    sensors.keep_exact(index, INPUTS)

                def act(observations) -> torch.Tensor:
                    # This runs before every step, so new measurements are due.
                    sensors.update(raw_env.episode_length_buf == 0)
                    inputs = sensors.observe(observations)
                    return model(inputs, stochastic_output=explores)

                rows = summarize(
                    run_episode(env, act, args.seconds),
                    args.speeds,
                    raw_env.reward_manager.active_terms,
                )
                results[version].append(
                    {"round": number, "condition": condition, "speeds": rows}
                )

    print("\n=== Diagnosis ===")
    for version, folder in args.runs.items():
        print(f"{version}: {folder}")
    print(f"{args.robots_per_speed} robots per line, {args.seconds:g} s")
    curves = {version: read_curves(folder) for version, folder in args.runs.items()}
    for version in args.runs:
        print_curves(version, curves[version])
    for version in args.runs:
        print_results(version, results[version], args.speeds)
    print(
        f"\nrode: near the platform's centre for the whole final {RIDE_TIME_S:g} s"
        "\noff-centre: on the platform for most of that time, but not at its centre"
        "\ncame off: was on the platform, but not for most of that time"
        "\nnever on: never put a foot on it"
        "\nThe second line of each row is the average points of the robots above it."
    )

    run_dir = args.output / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "runs": {version: str(folder) for version, folder in args.runs.items()},
        "seed": args.seed,
        "robots_per_speed": args.robots_per_speed,
        "seconds": args.seconds,
        "curves": curves,
        "results": results,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved to {run_dir}")
    env.close()


if __name__ == "__main__":
    main()
