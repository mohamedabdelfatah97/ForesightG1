"""Measure how much the simulated sensors slow the simulation down.

    python -m foresight_g1.scripts.time_sensors
    python -m foresight_g1.scripts.time_sensors --num-robots 4096

It runs the step-up task without sensors, then with each sensor at a low
resolution that could suit training, then with all of them.
"""

import argparse
import time

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

from foresight_g1.scripts.train_step_up import TASK_ID
from foresight_g1.sensors.g1_sensors import add_g1_sensors

WARM_UP_STEPS = 20
OFF = {"depth_height_px": 0, "colour_height_px": 0, "lidar_points": 0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-robots", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--camera-height", type=int, default=36, metavar="PX")
    parser.add_argument("--lidar-points", type=int, default=2000)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def robot_steps_per_second(
    args: argparse.Namespace, device: str, sensors: dict | None
) -> float:
    cfg = load_env_cfg(TASK_ID)
    cfg.scene.num_envs = args.num_robots
    if sensors is not None:
        add_g1_sensors(cfg, **sensors)
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    env.reset()
    actions = torch.zeros(args.num_robots, env.action_manager.total_action_dim)
    actions = actions.to(device)

    def run(steps: int) -> float:
        start = time.perf_counter()
        for _ in range(steps):
            env.step(actions)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        return time.perf_counter() - start

    run(WARM_UP_STEPS)
    seconds = run(args.steps)
    env.close()
    return args.num_robots * args.steps / seconds


def main() -> None:
    args = parse_args()
    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    depth = {"depth_height_px": args.camera_height}
    colour = {"colour_height_px": args.camera_height}
    lidar = {"lidar_points": args.lidar_points}
    setups = {
        "no new sensors": None,
        "IMUs": OFF,
        "IMUs + depth camera": OFF | depth,
        "IMUs + colour camera": OFF | colour,
        "IMUs + LiDAR": OFF | lidar,
        "all": depth | colour | lidar,
    }
    speeds = {
        name: robot_steps_per_second(args, device, sensors)
        for name, sensors in setups.items()
    }

    print(f"\n{args.num_robots} robots, {args.camera_height} px high images,")
    print(f"{args.lidar_points} LiDAR points per scan, a new reading every step\n")
    print(f"{'Sensors':<22}{'Robot steps/s':>14}{'Speed':>8}")
    baseline = speeds["no new sensors"]
    for name, speed in speeds.items():
        print(f"{name:<22}{speed:>14,.0f}{speed / baseline:>8.0%}")


if __name__ == "__main__":
    main()
