"""Record the reactive and the predictive G1 side by side, as an MP4 and a GIF.

    python -m foresight_g1.scripts.record_prediction --platform-speed 1.2

Both get the same model, start, platform and sensors, and nothing but those sensors. If
a robot falls, its panel stops at the fall. The panels below show the LiDAR's points
from above:

- white: where the platform really is
- green: where G1 believes it is
- orange: where G1 expects it to be when it steps on (predictive only)

Videos go to logs/prediction_video/, together with the robots' movements in motion.npz.
`replay_motion` plays those back.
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
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import ViewerConfig

from foresight_g1.environments.dynamic_playground.events import (
    move_platforms_at_speeds,
)
from foresight_g1.scripts.check_approach import PROJECT_ROOT
from foresight_g1.scripts.check_step_up import load_actor
from foresight_g1.scripts.motion_file import MotionRecorder
from foresight_g1.scripts.record_sensors import (
    PANEL_HEIGHT,
    PANEL_WIDTH,
    draw_platform,
    lidar_panel,
)
from foresight_g1.scripts.record_step_up import write_gif, write_mp4
from foresight_g1.scripts.train_step_up import TASK_ID, newest_model
from foresight_g1.sensors.boarding import AIMS, REACTIVE, RHYTHM
from foresight_g1.sensors.body_state import heading_of
from foresight_g1.sensors.g1_sensors import add_g1_sensors
from foresight_g1.sensors.sensor_policy import SensorPolicy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, help="default: newest trained model")
    parser.add_argument("--platform-speed", type=float, default=1.2, metavar="MPS")
    parser.add_argument("--amplitude", type=float, default=0.75, metavar="M")
    parser.add_argument("--aims", nargs="+", choices=AIMS, default=(REACTIVE, RHYTHM))
    parser.add_argument("--seconds", type=float, default=16.0)
    parser.add_argument("--seed", type=int, default=0, help="another start")
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "logs" / "prediction_video"
    )
    args = parser.parse_args()
    if args.platform_speed < 0.0 or args.amplitude <= 0.0:
        parser.error("--platform-speed cannot be negative, --amplitude must be positive")
    args.model = args.model or newest_model()
    if args.model is None or not args.model.exists():
        parser.error(f"model not found: {args.model}")
    return args


def what_it_does(policy: SensorPolicy) -> str:
    """One or two words about what G1 is doing."""
    if policy.tracker.estimate.on_board[0]:
        return "on the platform"
    if policy.planner is None or policy.planner.is_boarding[0]:
        return "walking to the platform"
    if not policy.planner.is_ready[0]:
        return "watching the platform"
    if not policy.planner.is_walking[0]:
        return "waiting for the right moment"
    return "walking to where it will be"


def draw_map(env: ManagerBasedRlEnv, policy: SensorPolicy) -> Image.Image:
    """The LiDAR's points from above, with the platform and what G1 expects."""
    scan = policy.readings.lidar.value[0]
    lidar = env.scene["lidar"].data
    panel = lidar_panel(
        scan[scan[:, 3] > 0, :3], lidar.quat_w[0], lidar.pos_w[0, 2].item()
    )
    robot = env.scene["robot"].data
    command = env.command_manager.get_term("twist")
    true_centre = command.stop_point_w[0] - robot.root_link_pos_w[0, :2]
    true_heading = heading_of(robot.root_link_quat_w)[0]
    draw_platform(
        panel, true_centre, true_centre.new_zeros(()), true_heading, "white"
    )
    estimate, planner = policy.tracker.estimate, policy.planner
    own_heading = heading_of(policy.body.state.quat)[0]
    if estimate.found[0]:
        draw_platform(
            panel, estimate.centre[0], estimate.heading[0], own_heading, "lime"
        )
    if (
        planner is not None
        and planner.is_ready[0]
        and planner.has_plan[0]
        and not planner.is_boarding[0]
    ):
        draw_platform(
            panel, planner.landing[0], estimate.heading[0], own_heading, "orange"
        )
    return panel


def record_aim(env, model, aim: str, args, motions: MotionRecorder) -> np.ndarray:
    """Return the frames of one run, as (time, height, width, 3)."""
    simulation = env.unwrapped
    # Both versions meet the platform at the same point of its slide.
    simulation.common_step_counter = 0
    simulation.reset(seed=args.seed)
    observations = env.get_observations()
    policy = SensorPolicy(env, model, aim)
    big, small = ImageFont.load_default(size=22), ImageFont.load_default(size=16)
    motions.start(aim)

    frames, fell = [], False
    with torch.no_grad():
        for step in range(round(args.seconds / simulation.step_dt)):
            if not fell:
                policy.update()
                frame = Image.new("RGB", (PANEL_WIDTH, 2 * PANEL_HEIGHT))
                frame.paste(Image.fromarray(simulation.render()), (0, 0))
                frame.paste(draw_map(simulation, policy), (0, PANEL_HEIGHT))
                draw = ImageDraw.Draw(frame)
                style = {"fill": "white", "stroke_width": 2, "stroke_fill": "black"}
                draw.text((12, 8), aim.capitalize(), font=big, **style)
                doing = f"{step * simulation.step_dt:4.1f} s, {what_it_does(policy)}"
                draw.text((12, 36), doing, font=small, **style)
                image = np.asarray(frame)
                motions.store()
                observations, _, dones, _ = env.step(policy(observations))
                fell = bool(dones[0])
            frames.append(image)
    motions.finish(fell)
    print(f"  {aim}: {'fell' if fell else 'stayed up'}")
    return np.stack(frames)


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
    # The same sensors as in `check_prediction`.
    add_g1_sensors(env_cfg, depth_height_px=36, colour_height_px=4, lidar_points=2000)
    agent_cfg = load_rl_cfg(TASK_ID)

    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array"),
        clip_actions=agent_cfg.clip_actions,
    )
    runner = load_runner_cls(TASK_ID)(env, asdict(agent_cfg), device=device)
    load_actor(runner, args.model, device)
    model = runner.get_inference_policy(device=device)

    print(f"\nModel: {args.model}, platform at {args.platform_speed:g} m/s")
    motions = MotionRecorder(env.unwrapped)
    panels = [record_aim(env, model, aim, args, motions) for aim in args.aims]
    frames = np.concatenate(panels, axis=2)

    run_dir = args.output / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    video = run_dir / "prediction.mp4"
    write_mp4(video, frames, fps=round(1.0 / env.unwrapped.step_dt))
    write_gif(run_dir / "prediction.gif", video, frames.shape[2])
    motions.save(
        run_dir / "motion.npz",
        models=[str(args.model)] * len(args.aims),
        platform_speed_mps=args.platform_speed,
        amplitude_m=args.amplitude,
        seed=args.seed,
    )
    print(f"\nSaved to {run_dir}")
    env.close()


if __name__ == "__main__":
    main()
