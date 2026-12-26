"""Test a step-up model next to the original walking model.

    python -m foresight_g1.scripts.check_step_up             # newest trained model
    python -m foresight_g1.scripts.check_step_up --model logs/step_up/<run>/model_300.pt
    python -m foresight_g1.scripts.check_step_up --viewer    # watch one robot

Both models get the same robots, starts and commands: 20 robots try to step onto
the platform and 20 more walk on flat ground. Results go to logs/step_up_check/.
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
from mjlab.viewer import NativeMujocoViewer

from foresight_g1.environments.dynamic_playground.step_up import (
    FOOT_DOWN_FORCE_N,
    PLATFORM_LEVELS_M,
    standing_on_platform,
)
from foresight_g1.scripts.check_approach import (
    CHECKPOINT,
    PROJECT_ROOT,
    strongest_force,
)
from foresight_g1.scripts.train_step_up import TASK_ID, widen_network


# A robot succeeds if it never falls and, through the final HOLD_TIME_S, stands
# still near the platform's centre. Stepping on the spot does not count, so both
# feet must be down for nearly all of that time.
SUCCESS_RATE_TARGET = 0.9
HOLD_TIME_S = 2.0
BOTH_FEET_DOWN_PERCENT = 95.0

# Flat walking may get at most this much worse than the original model.
WALKING_TOLERANCE = 0.10


def newest_model() -> Path | None:
    models = (PROJECT_ROOT / "logs" / "step_up").glob("*/model_*.pt")
    return max(models, key=lambda path: path.stat().st_mtime, default=None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, help="default: newest in logs/step_up")
    parser.add_argument("--original", type=Path, default=CHECKPOINT)
    parser.add_argument("--num-robots", type=int, default=20)
    parser.add_argument(
        "--height-cm",
        type=int,
        choices=[round(level * 100) for level in PLATFORM_LEVELS_M],
        default=10,
    )
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "logs" / "step_up_check"
    )
    args = parser.parse_args()
    if args.seconds <= HOLD_TIME_S:
        parser.error(f"--seconds must be more than {HOLD_TIME_S}")
    if args.model is None:
        args.model = newest_model()
        if args.model is None:
            parser.error("no trained model in logs/step_up, use --model")
    return args


def load_actor(runner, path: Path, device: str) -> None:
    """Load a step-up model, or a walking model with its new inputs unused."""
    saved = torch.load(path, map_location=device, weights_only=False)
    actor = runner.alg.actor
    weights = saved["actor_state_dict"]
    current = actor.state_dict()
    if weights["mlp.0.weight"].shape != current["mlp.0.weight"].shape:
        weights = widen_network(weights, current)
    actor.load_state_dict(weights)


def run_model(env: RslRlVecEnvWrapper, policy, args: argparse.Namespace) -> dict:
    raw_env = env.unwrapped
    scene = raw_env.scene
    robot = scene["robot"]
    command = raw_env.command_manager.get_term("twist")
    is_flat = command.is_flat.cpu()
    step_dt = raw_env.step_dt

    # Same starts and commands for every model.
    raw_env.reset(seed=args.seed)
    observations = env.get_observations()

    alive = torch.ones(env.num_envs, dtype=torch.bool)
    held = torch.ones(env.num_envs, dtype=torch.bool)
    reached = torch.zeros(env.num_envs, dtype=torch.bool)
    speed_errors, turn_errors, samples = [], [], []
    distances, both_feet, told_to_stand = [], [], []
    num_steps = round(args.seconds / step_dt)
    hold_start = num_steps - round(HOLD_TIME_S / step_dt)

    with torch.no_grad():
        for step in range(num_steps):
            observations, _, dones, _ = env.step(policy(observations))
            alive &= ~dones.cpu().bool()
            feet = strongest_force(scene["feet_platform_contact"])[..., 2].cpu()
            reached |= alive & (feet > FOOT_DOWN_FORCE_N).any(dim=1)
            if step >= hold_start:
                held &= standing_on_platform(raw_env).cpu()
                pelvis = robot.data.root_link_pos_w[:, :2]
                distances.append((command.stop_point_w - pelvis).norm(dim=1).cpu())
                both_feet.append((feet > FOOT_DOWN_FORCE_N).all(dim=1))
                told_to_stand.append(command.is_holding.cpu().clone())

            twist = command.command
            speed = robot.data.root_link_lin_vel_b[:, :2]
            turn = robot.data.root_link_ang_vel_b[:, 2]
            speed_errors.append((twist[:, :2] - speed).norm(dim=1).cpu())
            turn_errors.append((twist[:, 2] - turn).abs().cpu())
            samples.append(alive.clone())

    farthest_cm = 100.0 * torch.stack(distances).max(dim=0).values
    both_feet_percent = 100.0 * torch.stack(both_feet).float().mean(dim=0)
    told_percent = 100.0 * torch.stack(told_to_stand).float().mean(dim=0)
    still = both_feet_percent >= BOTH_FEET_DOWN_PERCENT
    outcomes = {
        "stands still on the platform": alive & held & still,
        "stepped up but left the centre": alive & reached & ~held,
        "at the centre but keeps stepping": alive & held & ~still,
        "stayed in front of the platform": alive & ~reached,
        "fell": ~alive,
    }
    valid = torch.stack(samples)[:, is_flat]
    upright = alive & ~is_flat
    return {
        "step_up": {
            name: int((robots & ~is_flat).sum()) for name, robots in outcomes.items()
        },
        # One value per step-up robot that never fell, over the final HOLD_TIME_S.
        "farthest_from_centre_cm": [
            round(value, 1) for value in farthest_cm[upright].tolist()
        ],
        "both_feet_down_percent": [
            round(value) for value in both_feet_percent[upright].tolist()
        ],
        "told_to_stand_percent": [
            round(value) for value in told_percent[upright].tolist()
        ],
        "flat_falls": int((~alive & is_flat).sum()),
        "flat_speed_error_mps": round(
            float(torch.stack(speed_errors)[:, is_flat][valid].mean()), 3
        ),
        "flat_turn_error_radps": round(
            float(torch.stack(turn_errors)[:, is_flat][valid].mean()), 3
        ),
    }


def print_report(results: dict[str, dict], checks: dict[str, bool], args) -> None:
    print(f"\nModel: {args.model}")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")

    print(f"\n{f'{args.height_cm} cm platform':<45}{'original':>10}{'new':>8}")
    for name in results["new"]["step_up"]:
        print(
            f"  {name:<43}{results['original']['step_up'][name]:>10}"
            f"{results['new']['step_up'][name]:>8}"
        )
    print(
        f"\nNew model, final {HOLD_TIME_S:g} s, "
        "one value per step-up robot that never fell"
    )
    for key, label in (
        ("farthest_from_centre_cm", "farthest from the centre [cm]"),
        ("both_feet_down_percent", "time with both feet down [%]"),
        ("told_to_stand_percent", "time told to stand still [%]"),
    ):
        values = " ".join(f"{value:g}" for value in sorted(results["new"][key]))
        print(f"  {label}: {values}")

    print("\nFlat ground")
    for key, label in (
        ("flat_falls", "falls"),
        ("flat_speed_error_mps", "speed error [m/s]"),
        ("flat_turn_error_radps", "turning error [rad/s]"),
    ):
        print(f"  {label:<43}{results['original'][key]:>10}{results['new'][key]:>8}")


def main() -> None:
    args = parse_args()
    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env_cfg = load_env_cfg(TASK_ID, play=True)
    env_cfg.seed = args.seed
    # The first half of the robots walk on flat ground, the rest step up.
    env_cfg.scene.num_envs = 1 if args.viewer else 2 * args.num_robots
    env_cfg.commands["twist"].flat_fraction = 0.0 if args.viewer else 0.5
    heights = [round(level * 100) for level in PLATFORM_LEVELS_M]
    env_cfg.commands["twist"].start_level = heights.index(args.height_cm)
    # Never cut an episode short during the measurement.
    env_cfg.episode_length_s = args.seconds + 1.0
    agent_cfg = load_rl_cfg(TASK_ID)

    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg=env_cfg, device=device),
        clip_actions=agent_cfg.clip_actions,
    )
    runner = load_runner_cls(TASK_ID)(env, asdict(agent_cfg), device=device)

    if args.viewer:
        load_actor(runner, args.model, device)
        NativeMujocoViewer(env, runner.get_inference_policy(device=device)).run()
        env.close()
        return

    results = {}
    for name, path in (("original", args.original), ("new", args.model)):
        load_actor(runner, path, device)
        results[name] = run_model(
            env, runner.get_inference_policy(device=device), args
        )

    new, original = results["new"], results["original"]
    successes = new["step_up"]["stands still on the platform"]
    limit = 1.0 + WALKING_TOLERANCE
    checks = {
        f"{successes} of {args.num_robots} stand still on the {args.height_cm} cm "
        f"platform (target {SUCCESS_RATE_TARGET:.0%})": (
            successes >= SUCCESS_RATE_TARGET * args.num_robots
        ),
        "flat walking is no worse than the original": (
            new["flat_falls"] <= original["flat_falls"]
            and new["flat_speed_error_mps"] <= limit * original["flat_speed_error_mps"]
            and new["flat_turn_error_radps"]
            <= limit * original["flat_turn_error_radps"]
        ),
    }
    print_report(results, checks, args)

    run_dir = args.output / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "model": str(args.model),
        "original": str(args.original),
        "seed": args.seed,
        "height_cm": args.height_cm,
        "checks": checks,
        "results": results,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved to {run_dir}")
    env.close()


if __name__ == "__main__":
    main()
