"""Show what the G1's simulated sensors see while it rides a moving platform.

    python -m foresight_g1.scripts.record_sensors
    python -m foresight_g1.scripts.record_sensors --platform-speed 0 --seconds 8

The video has four panels: the scene, the colour camera, the depth camera and the
LiDAR's points from above. The policy does not use these sensors yet. The script
also compares the measured points with the real floor and platform, which shows
whether the sensors are mounted and scaled correctly. Videos go to
logs/sensor_video/.
"""

import argparse
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

# Render without a window. Must be set before MuJoCo is imported.
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import quat_apply
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import ViewerConfig

from foresight_g1.environments.dynamic_playground.events import (
    move_platforms_at_speeds,
)
from foresight_g1.scripts.check_approach import PROJECT_ROOT
from foresight_g1.scripts.check_step_up import load_actor
from foresight_g1.scripts.record_step_up import write_mp4
from foresight_g1.scripts.train_step_up import TASK_ID, newest_model
from foresight_g1.sensors.g1_sensors import (
    IMU_SITES,
    add_g1_sensors,
    depth_image,
    depth_points,
    lidar_points,
)

PANEL_WIDTH = 480
PANEL_HEIGHT = 280
MAP_HALF_HEIGHT_M = 2.5
DEPTH_SHOWN_M = 4.0
PLATFORM_TOP_M = 0.10
# Half of the points must lie within this distance of a real surface.
MAX_SURFACE_ERROR_M = 0.005
GRAVITY_MPS2 = 9.81


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, help="default: newest trained model")
    parser.add_argument("--platform-speed", type=float, default=0.8, metavar="MPS")
    parser.add_argument("--amplitude", type=float, default=0.75, metavar="M")
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "logs" / "sensor_video"
    )
    args = parser.parse_args()
    args.model = args.model or newest_model()
    if args.model is None or not args.model.exists():
        parser.error(f"model not found: {args.model}")
    return args


def surface_error(points: torch.Tensor, pos: torch.Tensor, quat: torch.Tensor) -> float:
    """Median distance in metres of points to the floor or the platform's top."""
    height = (quat_apply(quat.expand(len(points), 4), points) + pos)[:, 2].abs()
    return torch.minimum(height, (height - PLATFORM_TOP_M).abs()).median().item()


def depth_panel(depth: torch.Tensor) -> Image.Image:
    """Near is bright, far is dark, and no measurement is red."""
    shade = (255 * (1.0 - depth / DEPTH_SHOWN_M).clamp(0.1, 1.0)).byte()
    image = shade[..., None].repeat(1, 1, 3)
    image[depth == 0] = image.new_tensor([120, 0, 0])
    return Image.fromarray(image.cpu().numpy())


def lidar_panel(points: torch.Tensor, quat: torch.Tensor, height: float) -> Image.Image:
    """LiDAR points from above, coloured by height. The robot faces up."""
    # Remove the tilt but keep the robot's own heading.
    world = quat_apply(quat.expand(len(points), 4), points)
    forward = quat_apply(quat, torch.tensor([1.0, 0.0, 0.0], device=quat.device))
    forward = forward[:2] / forward[:2].norm()
    ahead = world[:, :2] @ forward
    left = world[:, 1] * forward[0] - world[:, 0] * forward[1]
    above_floor = world[:, 2] + height

    scale = PANEL_HEIGHT / (2 * MAP_HALF_HEIGHT_M)
    column = (PANEL_WIDTH / 2 - left * scale).long()
    row = (PANEL_HEIGHT / 2 - ahead * scale).long()
    inside = (column >= 0) & (column < PANEL_WIDTH) & (row >= 0) & (row < PANEL_HEIGHT)
    colours = torch.tensor([[110, 135, 170], [60, 200, 255], [255, 170, 60]])
    kind = (above_floor > 0.05).long() + (above_floor > 0.16).long()
    image = np.full((PANEL_HEIGHT, PANEL_WIDTH, 3), 15, dtype=np.uint8)
    row, column = row[inside].cpu(), column[inside].cpu()
    # Draw each point as 2 x 2 pixels.
    for down, right in ((0, 0), (0, 1), (1, 0), (1, 1)):
        rows = (row + down).clamp(max=PANEL_HEIGHT - 1)
        columns = (column + right).clamp(max=PANEL_WIDTH - 1)
        image[rows, columns] = colours[kind[inside].cpu()]
    return Image.fromarray(image)


def main() -> None:
    args = parse_args()
    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env_cfg = load_env_cfg(TASK_ID, play=True)
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = 1
    env_cfg.episode_length_s = args.seconds + 1.0
    twist = env_cfg.commands["twist"]
    twist.flat_fraction = 0.0
    twist.debug_vis = False
    motion = env_cfg.events["move_platform"]
    motion.func = move_platforms_at_speeds
    motion.params = {
        "asset_cfg": motion.params["asset_cfg"],
        "amplitude_m": args.amplitude,
        "peak_speeds_mps": (args.platform_speed,),
    }
    env_cfg.viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.WORLD,
        lookat=(1.6, 0.0, 0.6),
        distance=4.2,
        azimuth=150.0,
        elevation=-20.0,
        enable_shadows=False,
        enable_reflections=False,
        width=PANEL_WIDTH,
        height=PANEL_HEIGHT,
    )
    add_g1_sensors(env_cfg, depth_height_px=140, colour_height_px=140)
    agent_cfg = load_rl_cfg(TASK_ID)

    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array"),
        clip_actions=agent_cfg.clip_actions,
    )
    runner = load_runner_cls(TASK_ID)(env, asdict(agent_cfg), device=device)
    load_actor(runner, args.model, device)
    policy = runner.get_inference_policy(device=device)

    simulation = env.unwrapped
    robot = simulation.scene["robot"]
    camera_site = robot.find_sites(IMU_SITES["camera"])[0][0]
    font = ImageFont.load_default(size=18)
    labels = ("Scene", "Colour camera", "Depth camera", "LiDAR from above")

    frames = []
    errors = {"depth camera": [], "LiDAR": []}
    gravity = {name: [] for name in ("pelvis", *IMU_SITES)}
    has_fallen = False
    observations = env.get_observations()
    with torch.no_grad():
        for _ in range(round(args.seconds / simulation.step_dt)):
            observations, _, dones, _ = env.step(policy(observations))
            if dones[0]:
                has_fallen = True
                break

            lidar = simulation.scene["lidar"].data
            points, is_valid = lidar_points(simulation, noise=False)
            camera_points = depth_points(depth_image(simulation, noise=False))[0]
            errors["LiDAR"].append(
                surface_error(points[0][is_valid[0]], lidar.pos_w[0], lidar.quat_w[0])
            )
            errors["depth camera"].append(
                surface_error(
                    camera_points[camera_points[:, 0] > 0],
                    robot.data.site_pos_w[0, camera_site],
                    robot.data.site_quat_w[0, camera_site],
                )
            )
            for name, values in gravity.items():
                sensor = "imu_lin_acc" if name == "pelvis" else f"{name}_imu_acc"
                values.append(simulation.scene[f"robot/{sensor}"].data[0].clone())

            noisy_points, _ = lidar_points(simulation)
            panels = (
                Image.fromarray(simulation.render()),
                Image.fromarray(
                    simulation.scene["colour_camera"].data.rgb[0].cpu().numpy()
                ),
                depth_panel(depth_image(simulation)[0]),
                lidar_panel(
                    noisy_points[0][is_valid[0]],
                    lidar.quat_w[0],
                    lidar.pos_w[0, 2].item(),
                ),
            )
            frame = Image.new("RGB", (2 * PANEL_WIDTH, 2 * PANEL_HEIGHT))
            for index, (panel, label) in enumerate(zip(panels, labels)):
                panel = panel.resize((PANEL_WIDTH, PANEL_HEIGHT), Image.NEAREST)
                ImageDraw.Draw(panel).text(
                    (10, 8),
                    label,
                    font=font,
                    fill="white",
                    stroke_width=2,
                    stroke_fill="black",
                )
                corner = (index % 2 * PANEL_WIDTH, index // 2 * PANEL_HEIGHT)
                frame.paste(panel, corner)
            frames.append(np.asarray(frame))

    if not frames:
        raise SystemExit("The robot fell in the first step, so there is no video.")

    print(f"\nModel: {args.model}")
    print(f"Robot: {'fell' if has_fallen else 'stayed up'}")
    print("\nMeasured points against the real floor and platform (without noise)")
    for name, values in errors.items():
        error = float(np.median(values))
        verdict = "OK" if error <= MAX_SURFACE_ERROR_M else "WRONG"
        print(f"  {name:<13} {error * 1000:5.1f} mm   {verdict}")
    # While riding, the robot moves with the platform, so only the average counts.
    print(f"\nAverage acceleration, about {GRAVITY_MPS2} m/s2 when balanced")
    for name, values in gravity.items():
        average = torch.stack(values).mean(dim=0).norm().item()
        print(f"  {name + ' IMU':<13} {average:5.2f} m/s2")
    print("\nLeft knee, last step")
    knee = robot.find_joints("left_knee_joint")[0][0]
    motor = robot.find_actuators("left_knee_joint")[0][0]
    for name, value, unit in (
        ("angle", robot.data.joint_pos[0, knee], "rad"),
        ("speed", robot.data.joint_vel[0, knee], "rad/s"),
        ("acceleration", robot.data.joint_acc[0, knee], "rad/s2"),
        ("torque", robot.data.actuator_force[0, motor], "Nm"),
    ):
        print(f"  {name:<13} {value.item():6.2f} {unit}")

    run_dir = args.output / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    video = run_dir / "sensors.mp4"
    write_mp4(video, np.stack(frames), fps=round(1.0 / simulation.step_dt))
    print(f"\nSaved to {run_dir}")
    env.close()


if __name__ == "__main__":
    main()
