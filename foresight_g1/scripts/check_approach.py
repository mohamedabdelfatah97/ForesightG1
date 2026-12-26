"""Walk G1 towards the still platform and measure what happens.

    python -m foresight_g1.scripts.check_approach            # measure, no window
    python -m foresight_g1.scripts.check_approach --viewer   # watch one robot

The measured run writes trajectory.csv and summary.json to logs/static_approach/.
"""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import euler_xyz_from_quat
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import NativeMujocoViewer

# Importing this module registers the ForesightG1 tasks.
import foresight_g1.environments.dynamic_playground  # noqa: F401
from foresight_g1.environments.dynamic_playground.static_approach import (
    FORWARD_SPEED_MPS,
)


TASK_ID = "ForesightG1-StaticApproach-v1"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "g1_flat_10k_20260824" / "model_9999.pt"
)

PLATFORM_CENTER_X_M = 2.0
PLATFORM_NEAR_EDGE_X_M = 1.25
PLATFORM_TOP_Z_M = 0.10

# Speed, drift and heading are measured before this line, where the feet
# cannot have touched the platform yet.
APPROACH_LINE_X_M = 0.8
SETTLE_TIME_S = 1.0

# A foot is "on top" when its sole is near the top surface and the platform
# mostly pushes it up, with at least this force. Scraping up the edge does not
# count, because that force is mostly horizontal.
SOLE_TOLERANCE_M = 0.03
SUPPORT_FORCE_N = 50.0

CSV_FIELDS = (
    "robot", "time_s", "x_m", "y_m", "z_m", "yaw_deg", "vx_body_mps",
    "left_sole_z_m", "right_sole_z_m",
    "left_ground_n", "right_ground_n",
    "left_platform_fx_n", "left_platform_fz_n",
    "right_platform_fx_n", "right_platform_fz_n",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--num-robots", type=int, default=20)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "logs" / "static_approach"
    )
    return parser.parse_args()


def strongest_force(sensor) -> torch.Tensor:
    """Return the strongest force on each foot in the last control step.

    The sensor reports the force the foot applies to the platform, so the sign
    is flipped: +z holds the foot up and -x pushes it back from the near edge.
    """
    history = sensor.data.force_history
    index = history.norm(dim=-1).argmax(dim=-1)
    index = index[..., None, None].expand(-1, -1, 1, 3)
    return -history.gather(2, index).squeeze(2)


class Recorder:
    """Read robot, foot and platform state, relative to each robot's origin."""

    def __init__(self, env: ManagerBasedRlEnv) -> None:
        self.env = env
        self.origins = env.scene.env_origins.clone()
        self.robot = env.scene["robot"]
        self.platform = env.scene["moving_platform"]
        self.platform_body_ids, _ = self.platform.find_bodies("moving_platform")
        self.sole_ids, _ = self.robot.find_sites(
            ("left_foot", "right_foot"), preserve_order=True
        )

    def read(self) -> dict[str, torch.Tensor]:
        data = self.robot.data
        _, _, yaw = euler_xyz_from_quat(data.root_link_quat_w)
        yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
        ground = self.env.scene["feet_ground_contact"].data.force
        platform = strongest_force(self.env.scene["feet_platform_contact"])
        state = {
            "position": data.root_link_pos_w - self.origins,
            "yaw_deg": torch.rad2deg(yaw),
            "vx": data.root_link_lin_vel_b[:, 0],
            "sole_z": data.site_pos_w[:, self.sole_ids, 2]
            - self.origins[:, 2:3],
            "ground_n": ground.norm(dim=-1),
            "platform_force": platform,
            "platform_position": self.platform.data.body_link_pos_w[
                :, self.platform_body_ids[0]
            ]
            - self.origins,
            "command": self.env.command_manager.get_command("twist"),
        }
        return {name: value.detach().cpu().clone() for name, value in state.items()}


def first_time(mask: torch.Tensor, step_dt: float) -> float | None:
    """Return the time of the first True entry, or None."""
    hits = mask.nonzero()
    return None if len(hits) == 0 else round((int(hits[0]) + 1) * step_dt, 3)


def summarize_robot(
    log: dict[str, torch.Tensor], steps: int, fell: bool, step_dt: float
) -> dict:
    """Summarize one robot from its first `steps` samples, before any fall."""
    log = {name: value[:steps] for name, value in log.items()}
    x, y = log["position"][:, 0], log["position"][:, 1]
    force = log["platform_force"]

    touch = force.norm(dim=-1) > 1.0
    on_top = (
        (force[..., 2] > SUPPORT_FORCE_N)
        & (force[..., 2] > force[..., :2].norm(dim=-1))
        & ((log["sole_z"] - PLATFORM_TOP_Z_M).abs() < SOLE_TOLERANCE_M)
    )

    result = {
        "fell": fell,
        "fall_time_s": round((steps + 1) * step_dt, 3) if fell else None,
        "max_x_m": round(float(x.max()), 3) if steps else 0.0,
        "first_platform_contact_s": first_time(touch.any(dim=1), step_dt),
        "left_on_top_s": first_time(on_top[:, 0], step_dt),
        "right_on_top_s": first_time(on_top[:, 1], step_dt),
        "reached_center_s": first_time(x >= PLATFORM_CENTER_X_M, step_dt),
    }

    crossed = (x >= APPROACH_LINE_X_M).nonzero()
    start = round(SETTLE_TIME_S / step_dt)
    result["reached_approach_line"] = len(crossed) > 0
    if len(crossed) > 0 and int(crossed[0]) > start:
        end = int(crossed[0])
        result["approach_speed_mps"] = round(
            float(x[end] - x[start]) / ((end - start) * step_dt), 3
        )
        result["approach_lateral_drift_m"] = round(float(y[end]), 3)
        result["approach_yaw_deg"] = round(float(log["yaw_deg"][end]), 1)

    if result["left_on_top_s"] and result["right_on_top_s"]:
        outcome = "both feet on top"
    elif result["left_on_top_s"] or result["right_on_top_s"]:
        outcome = "one foot on top"
    elif result["first_platform_contact_s"]:
        outcome = "touched the platform only"
    else:
        outcome = "never touched the platform"
    result["outcome"] = outcome + (", then fell" if fell else "")
    return result


def measure(env: RslRlVecEnvWrapper, policy, args: argparse.Namespace) -> None:
    raw_env = env.unwrapped
    step_dt = raw_env.step_dt
    num_steps = round(args.seconds / step_dt)

    observations, _ = env.reset()
    recorder = Recorder(raw_env)
    initial = recorder.read()

    valid_steps = torch.full((env.num_envs,), num_steps)
    fell = torch.zeros(env.num_envs, dtype=torch.bool)
    samples = []

    with torch.inference_mode():
        for step in range(num_steps):
            observations, _, dones, _ = env.step(policy(observations))
            # A fallen robot is reset inside env.step(), so its samples stop
            # counting from this step on.
            new_falls = dones.cpu().bool() & ~fell
            valid_steps[new_falls] = step
            fell |= new_falls
            samples.append(recorder.read())

    logs = {name: torch.stack([s[name] for s in samples]) for name in samples[0]}
    robots = [
        summarize_robot(
            {name: value[:, i] for name, value in logs.items()},
            int(valid_steps[i]),
            bool(fell[i]),
            step_dt,
        )
        for i in range(env.num_envs)
    ]

    expected_command = torch.tensor([FORWARD_SPEED_MPS, 0.0, 0.0])
    expected_platform = torch.tensor(
        [PLATFORM_CENTER_X_M, 0.0, PLATFORM_TOP_Z_M / 2]
    )
    platform_error = (logs["platform_position"] - expected_platform).abs().max()
    command_error = (logs["command"] - expected_command).abs().max()
    start_error = initial["position"][:, :2].norm(dim=-1).max()
    start_yaw = initial["yaw_deg"].abs().max()

    checks = {
        "platform stayed still (within 1 mm)": bool(platform_error < 1e-3),
        "started at the origin facing the platform": bool(
            start_error < 0.01 and start_yaw < 1.0
        ),
        f"command was always {FORWARD_SPEED_MPS} m/s forward": bool(
            command_error < 1e-5
        ),
        f"every robot walked to x = {APPROACH_LINE_X_M} m": all(
            r["reached_approach_line"] for r in robots
        ),
    }

    run_dir = args.output / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    write_csv(run_dir / "trajectory.csv", logs, valid_steps, step_dt)
    summary = {
        "task": TASK_ID,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(
            args.checkpoint.read_bytes()
        ).hexdigest(),
        "seed": args.seed,
        "seconds": args.seconds,
        "checks": checks,
        "robots": robots,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print_report(checks, robots, run_dir)


def write_csv(
    path: Path,
    logs: dict[str, torch.Tensor],
    valid_steps: torch.Tensor,
    step_dt: float,
) -> None:
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_FIELDS)
        for robot, steps in enumerate(valid_steps.tolist()):
            for step in range(steps):
                force = logs["platform_force"][step, robot]
                values = [
                    *logs["position"][step, robot].tolist(),
                    float(logs["yaw_deg"][step, robot]),
                    float(logs["vx"][step, robot]),
                    *logs["sole_z"][step, robot].tolist(),
                    *logs["ground_n"][step, robot].tolist(),
                    float(force[0, 0]), float(force[0, 2]),
                    float(force[1, 0]), float(force[1, 2]),
                ]
                writer.writerow(
                    [robot, f"{(step + 1) * step_dt:.2f}"]
                    + [f"{value:.4f}" for value in values]
                )


def print_report(checks: dict[str, bool], robots: list[dict], run_dir: Path) -> None:
    print("\nSetup checks")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")

    print("\nApproach, before reaching the platform (mean, worst)")
    for key, label, target in (
        ("approach_speed_mps", "speed [m/s]", FORWARD_SPEED_MPS),
        ("approach_lateral_drift_m", "sideways drift [m]", 0.0),
        ("approach_yaw_deg", "heading [deg]", 0.0),
    ):
        values = [r[key] for r in robots if key in r]
        if values:
            mean = sum(values) / len(values)
            worst = max(values, key=lambda value: abs(value - target))
            print(f"  {label:<20} {mean:+.3f}  {worst:+.3f}")

    print("\nAt the platform")
    outcomes = [r["outcome"] for r in robots]
    for outcome in sorted(set(outcomes), key=outcomes.count, reverse=True):
        print(f"  {outcomes.count(outcome):>3} of {len(robots)}  {outcome}")
    print(f"\nSaved to {run_dir}")


def main() -> None:
    args = parse_args()
    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    env_cfg = load_env_cfg(TASK_ID, play=True)
    env_cfg.scene.num_envs = 1 if args.viewer else args.num_robots
    env_cfg.seed = args.seed
    agent_cfg = load_rl_cfg(TASK_ID)

    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg=env_cfg, device=device),
        clip_actions=agent_cfg.clip_actions,
    )
    runner = load_runner_cls(TASK_ID)(env, asdict(agent_cfg), device=device)
    runner.load(
        str(args.checkpoint),
        load_cfg={"actor": True},
        strict=True,
        map_location=device,
    )
    policy = runner.get_inference_policy(device=device)

    if args.viewer:
        NativeMujocoViewer(env, policy).run()
    else:
        measure(env, policy, args)
    env.close()


if __name__ == "__main__":
    main()
