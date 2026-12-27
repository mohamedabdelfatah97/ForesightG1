"""Record models side by side on the same step, as an MP4 and a GIF.

    python -m foresight_g1.scripts.record_step_up            # original and newest
    python -m foresight_g1.scripts.record_step_up --models \\
        logs/step_up/<run>/model_100.pt logs/step_up/<run>/model_299.pt

The original walking model is always the first panel. Every model gets the same
start. With `--platform-speed 1.2` the platform slides from side to side, 1.2 m/s
at its fastest. If a robot falls, its panel stops at the fall. Videos go to
logs/step_up_video/, together with the robots' movements in motion.npz.
"""

import argparse
import os
import subprocess
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

# Render without a window. Must be set before MuJoCo is imported.
os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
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
from foresight_g1.environments.dynamic_playground.step_up import PLATFORM_LEVELS_M
from foresight_g1.scripts.check_approach import CHECKPOINT, PROJECT_ROOT
from foresight_g1.scripts.check_step_up import load_actor
from foresight_g1.scripts.motion_file import MotionRecorder
from foresight_g1.scripts.train_step_up import TASK_ID, newest_model


PANEL_WIDTH = 480
PANEL_HEIGHT = 400
GIF_FPS = 15
GIF_WIDTH = 900


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--models", type=Path, nargs="+", help="default: newest trained model"
    )
    parser.add_argument("--original", type=Path, default=CHECKPOINT)
    parser.add_argument(
        "--labels", nargs="+", help="one per panel, starting with the original model"
    )
    parser.add_argument(
        "--height-cm",
        type=int,
        choices=[round(level * 100) for level in PLATFORM_LEVELS_M],
        default=10,
    )
    parser.add_argument(
        "--platform-speed", type=float, default=0.0, metavar="MPS", help="peak speed"
    )
    parser.add_argument(
        "--amplitude",
        type=float,
        default=0.75,
        metavar="M",
        help="how far a moving platform slides to each side",
    )
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "logs" / "step_up_video"
    )
    args = parser.parse_args()
    if args.platform_speed < 0.0 or args.amplitude <= 0.0:
        parser.error("--platform-speed cannot be negative, --amplitude must be positive")
    if args.models is None:
        newest = newest_model()
        if newest is None:
            parser.error("no trained model in logs, use --models")
        args.models = [newest]
    if args.labels is None:
        args.labels = ["Before training", *map(label_for, args.models)]
    if len(args.labels) != 1 + len(args.models):
        parser.error("--labels needs one label for the original and one per model")
    for path in (args.original, *args.models):
        if not path.exists():
            parser.error(f"model not found: {path}")
    return args


def label_for(path: Path) -> str:
    iteration = path.stem.removeprefix("model_")
    return f"After {iteration} iterations" if iteration.isdigit() else path.stem


def record_model(
    env, policy, label: str, args: argparse.Namespace, motion: MotionRecorder
) -> np.ndarray:
    """Return the labelled frames of one run, as (time, height, width, 3)."""
    motion.start(label)
    # Every model meets the platform at the same point of its slide.
    env.unwrapped.common_step_counter = 0
    env.unwrapped.reset(seed=args.seed)
    observations = env.get_observations()
    font = ImageFont.load_default(size=22)

    frames = []
    fell = False
    with torch.no_grad():
        for _ in range(round(args.seconds / env.unwrapped.step_dt)):
            if not fell:
                image = Image.fromarray(env.unwrapped.render())
                ImageDraw.Draw(image).text(
                    (12, 10),
                    label,
                    font=font,
                    fill="white",
                    stroke_width=2,
                    stroke_fill="black",
                )
                frame = np.asarray(image)
                motion.store()
                observations, _, dones, _ = env.step(policy(observations))
                fell = bool(dones[0])
            frames.append(frame)
    motion.finish(fell)
    print(f"  {label}: {'fell' if fell else 'stayed up'}")
    return np.stack(frames)


def write_mp4(path: Path, frames: np.ndarray, fps: int) -> None:
    height, width = frames.shape[1:3]
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error"]
        + ["-f", "rawvideo", "-pix_fmt", "rgb24"]
        + ["-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)],
        input=frames.tobytes(),
        check=True,
    )


def write_gif(path: Path, video: Path, video_width: int) -> None:
    width = min(GIF_WIDTH, video_width)
    filters = (
        f"fps={GIF_FPS},scale={width}:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer"
    )
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error"]
        + ["-i", str(video), "-filter_complex", filters, str(path)],
        check=True,
    )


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
    heights = [round(level * 100) for level in PLATFORM_LEVELS_M]
    twist.start_level = heights.index(args.height_cm)
    is_moving = args.platform_speed > 0.0
    motion = env_cfg.events["move_platform"]
    motion.func = move_platforms_at_speeds
    motion.params = {
        "asset_cfg": motion.params["asset_cfg"],
        "amplitude_m": args.amplitude,
        "peak_speeds_mps": (args.platform_speed,),
    }
    env_cfg.viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.WORLD,
        lookat=(1.8 if is_moving else 1.2, 0.0, 0.55),
        # A sliding platform needs a wider view.
        distance=4.6 if is_moving else 3.4,
        azimuth=150.0 if is_moving else 115.0,
        elevation=-22.0,
        enable_shadows=False,
        enable_reflections=False,
        width=PANEL_WIDTH,
        height=PANEL_HEIGHT,
    )
    agent_cfg = load_rl_cfg(TASK_ID)

    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array"),
        clip_actions=agent_cfg.clip_actions,
    )
    runner = load_runner_cls(TASK_ID)(env, asdict(agent_cfg), device=device)

    panels = []
    motions = MotionRecorder(env.unwrapped)
    print(f"\n{args.height_cm} cm platform, peak speed {args.platform_speed:g} m/s")
    for label, path in zip(args.labels, (args.original, *args.models)):
        load_actor(runner, path, device)
        policy = runner.get_inference_policy(device=device)
        panels.append(record_model(env, policy, label, args, motions))
    frames = np.concatenate(panels, axis=2)

    run_dir = args.output / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    video = run_dir / "step_up.mp4"
    write_mp4(video, frames, fps=round(1.0 / env.unwrapped.step_dt))
    write_gif(run_dir / "step_up.gif", video, frames.shape[2])
    motions.save(
        run_dir / "motion.npz",
        models=[str(path) for path in (args.original, *args.models)],
        platform_speed_mps=args.platform_speed,
        amplitude_m=args.amplitude,
        seed=args.seed,
    )
    print(f"\nSaved to {run_dir}")
    env.close()


if __name__ == "__main__":
    main()
