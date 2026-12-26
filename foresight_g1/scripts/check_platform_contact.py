"""Check that the platform carries a load and that foot contact is detected.

    python -m foresight_g1.scripts.check_platform_contact

G1 and a loose 5 kg box stand on the platform while it stays still, then moves
at three speeds. The box decides whether the physics is right. How well G1 rides
is reported too, but it was never trained for that, so it is not a check.

Results are written to logs/platform_contact/.
"""

import argparse
import json
import math
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import NativeMujocoViewer

from foresight_g1.environments.dynamic_playground.contact_test import (
    BOX_HALF_SIZE_M,
    BOX_MASS_KG,
    PLATFORM_TOP_Z_M,
)
from foresight_g1.scripts.check_approach import (
    CHECKPOINT,
    PROJECT_ROOT,
    strongest_force,
)


TASK_ID = "ForesightG1-ContactTest-v1"
GRAVITY = 9.81

# Name, amplitude [m], period [s]. "full" is the original platform motion.
MOTIONS = (
    ("still", 0.0, 4.0),
    ("slow", 0.10, 8.0),
    ("medium", 0.30, 4.0),
    ("full", 0.75, 4.0),
)
RAMP_S = 2.0

FORCE_TOLERANCE = 0.05
TRACKING_TOLERANCE_M = 0.002
HEIGHT_TOLERANCE_M = 0.01

# MuJoCo's friction is slightly soft, so a carried box lags by a few percent of
# the platform's travel. That lag does not build up over time. A box that is
# not carried at all would slip by 100%.
SLIP_TOLERANCE = 0.05
PLATFORM_HALF_SIZE_M = 0.75


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--num-robots", type=int, default=20)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--viewer",
        choices=[name for name, _, _ in MOTIONS],
        help="watch one robot at this platform speed instead of measuring",
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "logs" / "platform_contact"
    )
    args = parser.parse_args()
    if args.seconds <= 2 * RAMP_S:
        parser.error(f"--seconds must be more than {2 * RAMP_S}")
    return args


def planned_y(time_s: float, amplitude: float, period: float) -> float:
    ramp = min(time_s / RAMP_S, 1.0)
    return amplitude * ramp * math.sin(2.0 * math.pi * time_s / period)


def run_motion(
    env: RslRlVecEnvWrapper, policy, amplitude: float, period: float, seconds: float
) -> dict:
    """Run one platform motion and measure the box, the feet and the robot."""
    raw_env = env.unwrapped
    scene = raw_env.scene
    step_dt = raw_env.step_dt
    platform, box, robot = scene["moving_platform"], scene["load_box"], scene["robot"]
    body = platform.find_bodies("moving_platform")[0][0]
    origins = scene.env_origins

    set_motion(raw_env, amplitude, period)
    observations, _ = env.reset()

    alive = torch.ones(env.num_envs, dtype=torch.bool)
    rows = []
    with torch.no_grad():
        for step in range(round(seconds / step_dt)):
            observations, _, dones, _ = env.step(policy(observations))
            # A fallen robot resets its whole scene, so stop counting it.
            alive &= ~dones.cpu().bool()
            feet = strongest_force(scene["feet_platform_contact"])
            ground = scene["feet_ground_contact"].data.force
            box_force = scene["box_platform_contact"].data.force[:, 0]
            platform_pos = (platform.data.body_link_pos_w[:, body] - origins).cpu()
            robot_pos = (robot.data.root_link_pos_w - origins).cpu()
            rows.append(
                {
                    "alive": alive.clone(),
                    "platform_x": platform_pos[:, 0],
                    "platform_y": platform_pos[:, 1],
                    "planned_y": torch.full(
                        (env.num_envs,),
                        planned_y((step + 1) * step_dt, amplitude, period),
                    ),
                    "box_y": (box.data.root_link_pos_w - origins)[:, 1].cpu(),
                    "box_z": (box.data.root_link_pos_w - origins)[:, 2].cpu(),
                    "robot_x": robot_pos[:, 0],
                    "robot_y": robot_pos[:, 1],
                    # The sensor reports the push on the platform (downwards).
                    "box_n": -box_force[:, 2].cpu(),
                    "feet_n": feet[..., 2].sum(dim=1).cpu(),
                    "both_feet": (feet[..., 2] > 1.0).all(dim=1).cpu(),
                    "ground_n": ground.norm(dim=-1).sum(dim=1).cpu(),
                }
            )

    logs = {name: torch.stack([row[name] for row in rows]) for name in rows[0]}
    settled = logs["alive"].clone()
    settled[: round(RAMP_S / step_dt)] = False
    if not settled.any():
        raise RuntimeError("Every robot fell before the platform reached full speed.")

    # G1 rode the platform if it never fell and never left the footprint.
    robot_offset = torch.maximum(
        (logs["robot_x"] - logs["platform_x"]).abs(),
        (logs["robot_y"] - logs["platform_y"]).abs(),
    )
    rode = alive & (robot_offset < PLATFORM_HALF_SIZE_M).all(dim=0)

    def slip(name: str, robots: torch.Tensor) -> float | None:
        """Largest movement relative to the platform, over the given robots."""
        relative = logs[name] - logs["platform_y"]
        ranges = [
            float(values.max() - values.min())
            for i in robots.nonzero().flatten().tolist()
            if len(values := relative[settled[:, i], i]) > 0
        ]
        return round(max(ranges), 4) if ranges else None

    tracking = (logs["platform_y"] - logs["planned_y"]).abs()[logs["alive"]]
    height = (logs["box_z"] - PLATFORM_TOP_Z_M - BOX_HALF_SIZE_M).abs()
    return {
        "peak_speed_mps": round(amplitude * 2.0 * math.pi / period, 3),
        "tracking_error_m": round(float(tracking.max()), 4),
        "travel_m": round(2.0 * amplitude, 3),
        "box_slip_m": slip("box_y", torch.ones_like(alive)),
        "box_height_error_m": round(float(height[settled].max()), 4),
        "box_force_n": round(float(logs["box_n"][settled].mean()), 2),
        "feet_force_n": round(float(logs["feet_n"][settled].mean()), 1),
        "both_feet_fraction": round(
            float(logs["both_feet"][settled].float().mean()), 3
        ),
        "ground_force_n": round(float(logs["ground_n"][settled].max()), 2),
        "robots_rode": int(rode.sum()),
        "robot_slip_m": slip("robot_y", rode),
    }


def set_motion(raw_env: ManagerBasedRlEnv, amplitude: float, period: float) -> None:
    params = raw_env.event_manager.get_term_cfg("move_platform").params
    params.update(amplitude_m=amplitude, period_s=period, ramp_s=RAMP_S)
    # Start the motion from its beginning, with the platform centred.
    raw_env.common_step_counter = 0
    zeros = torch.zeros((raw_env.num_envs, 1), device=raw_env.device)
    raw_env.scene["moving_platform"].write_joint_state_to_sim(zeros, zeros)


def measure(env: RslRlVecEnvWrapper, policy, args: argparse.Namespace) -> None:
    model = env.unwrapped.sim.mj_model
    robot_weight = float(model.body("robot/pelvis").subtreemass[0]) * GRAVITY
    box_weight = BOX_MASS_KG * GRAVITY

    results = {
        name: run_motion(env, policy, amplitude, period, args.seconds)
        for name, amplitude, period in MOTIONS
    }
    still = results["still"]
    checks = {
        "still platform holds up the box": (
            abs(still["box_force_n"] / box_weight - 1.0) < FORCE_TOLERANCE
            and still["box_height_error_m"] < HEIGHT_TOLERANCE_M
        ),
        "both feet are detected on the platform": (
            abs(still["feet_force_n"] / robot_weight - 1.0) < FORCE_TOLERANCE
            and still["both_feet_fraction"] > 0.95
        ),
        "the ground sensor stays silent on the platform": (
            still["ground_force_n"] < 1.0
        ),
    }
    for name, _, _ in MOTIONS[1:]:
        result = results[name]
        checks[f"{name} platform follows its planned path"] = (
            result["tracking_error_m"] < TRACKING_TOLERANCE_M
        )
        checks[f"{name} platform carries the box"] = (
            result["box_slip_m"] < SLIP_TOLERANCE * result["travel_m"]
            and result["box_height_error_m"] < HEIGHT_TOLERANCE_M
        )

    run_dir = args.output / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "task": TASK_ID,
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "seconds": args.seconds,
        "robot_weight_n": round(robot_weight, 1),
        "box_weight_n": round(box_weight, 1),
        "checks": checks,
        "motions": results,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\nPlatform checks")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    print(f"\nForces on the still platform (weights: box {box_weight:.0f} N, "
          f"G1 {robot_weight:.0f} N)")
    print(f"  box {still['box_force_n']:.0f} N, feet {still['feet_force_n']:.0f} N")
    print("\nMotion   top speed    travel   box slip   G1 stayed on   G1 slip")
    for name, result in results.items():
        g1_slip = result["robot_slip_m"]
        g1_text = "-" if g1_slip is None else f"{g1_slip * 100:.1f} cm"
        print(
            f"  {name:<7}{result['peak_speed_mps']:>5.2f} m/s"
            f"{result['travel_m'] * 100:>7.0f} cm"
            f"{result['box_slip_m'] * 100:>8.1f} cm"
            f"{result['robots_rode']:>8} of {args.num_robots:<2}"
            f"{g1_text:>12}"
        )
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
        amplitude, period = next(m[1:] for m in MOTIONS if m[0] == args.viewer)
        set_motion(env.unwrapped, amplitude, period)
        NativeMujocoViewer(env, policy).run()
    else:
        measure(env, policy, args)
    env.close()


if __name__ == "__main__":
    main()
