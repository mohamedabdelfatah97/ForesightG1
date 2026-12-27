"""Test how well a step-up model copes with a platform that moves sideways.

    python -m foresight_g1.scripts.check_moving_step_up              # newest model
    python -m foresight_g1.scripts.check_moving_step_up --viewer 0.1 # watch one robot

Every platform speed gets its own group of robots. They walk to the platform,
step onto it while it slides left and right, and ride it. This only measures:
nothing is trained. Results go to logs/moving_step_up_check/.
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

from foresight_g1.environments.dynamic_playground.events import (
    move_platforms_at_speeds,
)
from foresight_g1.environments.dynamic_playground.step_up import (
    FOOT_DOWN_FORCE_N,
    PLATFORM_LEVELS_M,
    standing_on_platform,
)
from foresight_g1.scripts.check_approach import PROJECT_ROOT, strongest_force
from foresight_g1.scripts.check_step_up import (
    BOTH_FEET_DOWN_PERCENT,
    load_actor,
)
from foresight_g1.scripts.train_step_up import TASK_ID, newest_model


# The platform's fastest speed, reached in the middle of each slide.
PEAK_SPEEDS_MPS = (0.0, 0.05, 0.10, 0.20, 0.30)

# A robot rides the platform if it never falls and stays near the platform's
# centre through the final RIDE_TIME_S.
RIDE_TIME_S = 5.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, help="default: newest trained model")
    parser.add_argument("--robots-per-speed", type=int, default=100)
    parser.add_argument(
        "--speeds", type=float, nargs="+", default=PEAK_SPEEDS_MPS, metavar="MPS"
    )
    parser.add_argument(
        "--amplitude",
        type=float,
        default=0.30,
        metavar="M",
        help="how far the platform slides to each side",
    )
    parser.add_argument(
        "--height-cm",
        type=int,
        choices=[round(level * 100) for level in PLATFORM_LEVELS_M],
        default=10,
    )
    parser.add_argument("--seconds", type=float, default=16.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--viewer",
        type=float,
        metavar="MPS",
        help="watch one robot at this platform speed instead of measuring",
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "logs" / "moving_step_up_check"
    )
    args = parser.parse_args()
    if args.seconds <= RIDE_TIME_S:
        parser.error(f"--seconds must be more than {RIDE_TIME_S}")
    if min(args.speeds) < 0.0 or (args.viewer is not None and args.viewer < 0.0):
        parser.error("speeds cannot be negative")
    if args.amplitude <= 0.0:
        parser.error("--amplitude must be positive")
    if args.model is None:
        args.model = newest_model()
        if args.model is None:
            parser.error("no trained model in logs, use --model")
    return args


def median(values: torch.Tensor) -> float | None:
    """The middle value, leaving out robots without one."""
    values = values[~values.isnan()]
    return round(float(values.median()), 2) if len(values) > 0 else None


def run_model(env: RslRlVecEnvWrapper, policy, args: argparse.Namespace) -> list[dict]:
    """Run every robot once and return one row of results per platform speed."""
    raw_env = env.unwrapped
    scene = raw_env.scene
    robot, platform = scene["robot"], scene["moving_platform"]
    command = raw_env.command_manager.get_term("twist")
    step_dt = raw_env.step_dt

    alive = torch.ones(env.num_envs, dtype=torch.bool)
    reached = torch.zeros(env.num_envs, dtype=torch.bool)
    arrived = reached.clone()
    rode = alive.clone()
    first_step_s = torch.full((env.num_envs,), torch.nan)
    first_step_speed, centred_s = first_step_s.clone(), first_step_s.clone()
    distances, both_feet, platform_speeds = [], [], []
    num_steps = round(args.seconds / step_dt)
    ride_start = num_steps - round(RIDE_TIME_S / step_dt)

    observations = env.get_observations()
    with torch.no_grad():
        for step in range(num_steps):
            observations, _, dones, _ = env.step(policy(observations))
            # A fallen robot restarts, so stop counting it.
            alive &= ~dones.cpu().bool()
            feet = strongest_force(scene["feet_platform_contact"])[..., 2].cpu()
            on_platform = standing_on_platform(raw_env).cpu()
            platform_speeds.append(platform.data.joint_vel[:, 0].abs().cpu())
            stepped = alive & (feet > FOOT_DOWN_FORCE_N).any(dim=1)
            time_s = (step + 1) * step_dt
            is_first = stepped & ~reached
            first_step_s[is_first] = time_s
            first_step_speed[is_first] = platform_speeds[-1][is_first]
            centred_s[alive & on_platform & ~arrived] = time_s
            reached |= stepped
            arrived |= alive & on_platform
            if step >= ride_start:
                rode &= on_platform
                pelvis = robot.data.root_link_pos_w[:, :2]
                distances.append((command.stop_point_w - pelvis).norm(dim=1).cpu())
                both_feet.append((feet > FOOT_DOWN_FORCE_N).all(dim=1))

    rode &= alive
    farthest_cm = 100.0 * torch.stack(distances).max(dim=0).values
    both_feet_percent = 100.0 * torch.stack(both_feet).float().mean(dim=0)
    fastest = torch.stack(platform_speeds).max(dim=0).values

    rows = []
    for index, speed in enumerate(args.speeds):
        group = torch.zeros(env.num_envs, dtype=torch.bool)
        start = index * args.robots_per_speed
        group[start : start + args.robots_per_speed] = True
        riders = group & rode
        outcomes = {
            "rode": riders,
            "stood_still": riders & (both_feet_percent >= BOTH_FEET_DOWN_PERCENT),
            "off_centre": group & alive & reached & ~rode,
            "never_reached": group & alive & ~reached,
            "fell_stepping_up": group & ~alive & ~arrived,
            "fell_riding": group & ~alive & arrived,
        }
        rows.append(
            {
                "peak_speed_mps": speed,
                "peak_acceleration_mps2": round(speed**2 / args.amplitude, 2),
                "measured_peak_speed_mps": round(float(fastest[group].max()), 3),
                **{name: int(robots.sum()) for name, robots in outcomes.items()},
                "farthest_from_centre_cm": (
                    round(float(farthest_cm[riders].max()), 1) if riders.any() else None
                ),
                # Half of the robots were faster than this.
                "first_step_s": median(first_step_s[group]),
                "first_step_platform_speed_mps": median(first_step_speed[group]),
                "reached_centre_s": median(centred_s[riders]),
            }
        )
    return rows


def print_report(rows: list[dict], args: argparse.Namespace) -> None:
    print(f"\nModel: {args.model}")
    print(
        f"{args.robots_per_speed} robots per speed, {args.height_cm} cm platform, "
        f"sliding {args.amplitude:g} m to each side\n"
    )
    print(f"{'platform peak speed [m/s]':<44}" + "".join(
        f"{row['peak_speed_mps']:>8g}" for row in rows
    ))
    for key, label in (
        ("peak_acceleration_mps2", "platform peak acceleration [m/s^2]"),
        ("rode", f"rode it for the final {RIDE_TIME_S:g} s"),
        ("stood_still", "  of these, stood still"),
        ("off_centre", "on it, but over 25 cm from the centre"),
        ("never_reached", "never got a foot on it"),
        ("fell_stepping_up", "fell while stepping up"),
        ("fell_riding", "fell after reaching the centre"),
        ("farthest_from_centre_cm", "riders: farthest from the centre [cm]"),
    ):
        values = ("-" if row[key] is None else row[key] for row in rows)
        print(f"{label:<44}" + "".join(f"{value:>8}" for value in values))


def main() -> None:
    args = parse_args()
    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    watching = args.viewer is not None
    speeds = (args.viewer,) if watching else tuple(args.speeds)

    env_cfg = load_env_cfg(TASK_ID, play=True)
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = 1 if watching else len(speeds) * args.robots_per_speed
    env_cfg.commands["twist"].flat_fraction = 0.0
    heights = [round(level * 100) for level in PLATFORM_LEVELS_M]
    env_cfg.commands["twist"].start_level = heights.index(args.height_cm)
    # Never cut an episode short during the measurement.
    env_cfg.episode_length_s = args.seconds + 1.0
    motion = env_cfg.events["move_platform"]
    motion.func = move_platforms_at_speeds
    motion.params = {
        "asset_cfg": motion.params["asset_cfg"],
        "amplitude_m": args.amplitude,
        "peak_speeds_mps": speeds,
    }
    agent_cfg = load_rl_cfg(TASK_ID)

    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg=env_cfg, device=device),
        clip_actions=agent_cfg.clip_actions,
    )
    runner = load_runner_cls(TASK_ID)(env, asdict(agent_cfg), device=device)
    load_actor(runner, args.model, device)
    policy = runner.get_inference_policy(device=device)

    if watching:
        NativeMujocoViewer(env, policy).run()
        env.close()
        return

    rows = run_model(env, policy, args)
    print_report(rows, args)

    run_dir = args.output / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "model": str(args.model),
        "seed": args.seed,
        "height_cm": args.height_cm,
        "robots_per_speed": args.robots_per_speed,
        "amplitude_m": args.amplitude,
        "seconds": args.seconds,
        "speeds": rows,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved to {run_dir}")
    env.close()


if __name__ == "__main__":
    main()
