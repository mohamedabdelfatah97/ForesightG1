"""Steer G1 to a stop just before the still platform and measure the result.

    python -m foresight_g1.scripts.check_stop            # measure, no window
    python -m foresight_g1.scripts.check_stop --viewer   # watch one robot

The measured run writes trajectory.csv and summary.json to logs/stop_at_edge/.
"""

import argparse
import hashlib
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

from foresight_g1.scripts.check_approach import (
    CHECKPOINT,
    PROJECT_ROOT,
    Recorder,
    write_csv,
)


TASK_ID = "ForesightG1-StopAtEdge-v1"

# Success means all of these: no fall, no foot on the platform, and through the
# final HOLD_TIME_S the pelvis stays within POSITION_TOLERANCE_M of the stop
# point, moves less than HOLD_DRIFT_M and faces the platform within
# YAW_TOLERANCE_DEG.
SUCCESS_RATE_TARGET = 0.9
HOLD_TIME_S = 2.0
POSITION_TOLERANCE_M = 0.15
HOLD_DRIFT_M = 0.05
YAW_TOLERANCE_DEG = 10.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--num-robots", type=int, default=20)
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "logs" / "stop_at_edge"
    )
    args = parser.parse_args()
    if args.seconds <= HOLD_TIME_S:
        parser.error(f"--seconds must be more than {HOLD_TIME_S}")
    return args


def summarize_robot(
    log: dict[str, torch.Tensor],
    start: dict[str, torch.Tensor],
    stop_point: torch.Tensor,
    steps: int,
    fell: bool,
    step_dt: float,
) -> dict:
    """Judge one robot from its samples before any fall."""
    log = {name: value[:steps] for name, value in log.items()}
    result = {
        "start_x_m": round(float(start["position"][0]), 3),
        "start_y_m": round(float(start["position"][1]), 3),
        "start_yaw_deg": round(float(start["yaw_deg"]), 1),
        "fell": fell,
        "fall_time_s": round((steps + 1) * step_dt, 3) if fell else None,
        "touched_platform": bool((log["platform_force"].norm(dim=-1) > 1.0).any()),
    }
    if fell:
        result["outcome"] = "fell"
        return result

    hold = log["position"][-round(HOLD_TIME_S / step_dt) :, :2]
    error = hold - stop_point
    result["final_error_x_m"] = round(float(error[-1, 0]), 3)
    result["final_error_y_m"] = round(float(error[-1, 1]), 3)
    result["final_yaw_deg"] = round(float(log["yaw_deg"][-1]), 1)
    result["worst_hold_error_m"] = round(float(error.norm(dim=1).max()), 3)
    result["hold_drift_m"] = round(float((hold - hold[0]).norm(dim=1).max()), 3)

    if result["touched_platform"]:
        result["outcome"] = "touched the platform"
    elif result["worst_hold_error_m"] > POSITION_TOLERANCE_M:
        result["outcome"] = "stopped in the wrong place"
    elif result["hold_drift_m"] > HOLD_DRIFT_M:
        result["outcome"] = "did not stand still"
    elif abs(result["final_yaw_deg"]) > YAW_TOLERANCE_DEG:
        result["outcome"] = "not facing the platform"
    else:
        result["outcome"] = "stopped before the edge"
    return result


def measure(env: RslRlVecEnvWrapper, policy, args: argparse.Namespace) -> None:
    raw_env = env.unwrapped
    step_dt = raw_env.step_dt
    num_steps = round(args.seconds / step_dt)

    observations, _ = env.reset()
    recorder = Recorder(raw_env)
    start = recorder.read()
    command = raw_env.command_manager.get_term("twist")
    stop_points = (command.stop_point_w - recorder.origins[:, :2]).cpu().clone()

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
            {name: value[i] for name, value in start.items()},
            stop_points[i],
            int(valid_steps[i]),
            bool(fell[i]),
            step_dt,
        )
        for i in range(env.num_envs)
    ]
    successes = sum(r["outcome"] == "stopped before the edge" for r in robots)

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
        "successes": successes,
        "robots": robots,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print_report(robots, successes, stop_points[0], run_dir)


def print_report(
    robots: list[dict], successes: int, stop_point: torch.Tensor, run_dir: Path
) -> None:
    passed = successes >= SUCCESS_RATE_TARGET * len(robots)
    print(f"\nStop point: x = {float(stop_point[0]):.2f} m")
    print(
        f"  {'PASS' if passed else 'FAIL'}  {successes} of {len(robots)} stopped "
        f"before the edge (target {SUCCESS_RATE_TARGET:.0%})"
    )

    print("\nOutcomes")
    outcomes = [r["outcome"] for r in robots]
    for outcome in sorted(set(outcomes), key=outcomes.count, reverse=True):
        print(f"  {outcomes.count(outcome):>3} of {len(robots)}  {outcome}")

    print("\nRobots that stayed up (mean, worst)")
    for key, label in (
        ("final_error_x_m", "forward error [m]"),
        ("final_error_y_m", "sideways error [m]"),
        ("final_yaw_deg", "heading [deg]"),
        ("hold_drift_m", "drift while holding [m]"),
    ):
        values = [r[key] for r in robots if key in r]
        if values:
            mean = sum(values) / len(values)
            print(f"  {label:<25} {mean:+.3f}  {max(values, key=abs):+.3f}")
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
