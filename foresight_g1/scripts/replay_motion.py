"""Play back saved movements, without the trained model and without physics.

    python -m foresight_g1.scripts.replay_motion logs/prediction_video/<run>/motion.npz
    python -m foresight_g1.scripts.replay_motion <file> --video replay.mp4

The first command opens a window. The robots of a file stand side by side, each with its
own platform. See `motion_file` for what the file holds.
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Render videos without a window. Must be set before MuJoCo is imported.
if "--video" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import mujoco.viewer
import numpy as np

from foresight_g1.scripts.record_step_up import write_mp4
from src.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg

SPACING_M = 3.6
VIDEO_WIDTH, VIDEO_HEIGHT = 1280, 720


def build_scene(motion) -> mujoco.MjModel:
    """A floor with one G1 and one platform per recorded robot."""
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth = VIDEO_WIDTH
    spec.visual.global_.offheight = VIDEO_HEIGHT
    spec.add_texture(
        name="floor",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=(0.22, 0.27, 0.33),
        rgb2=(0.16, 0.20, 0.25),
        width=300,
        height=300,
    )
    floor = spec.add_material(name="floor", texrepeat=(1, 1), texuniform=True)
    floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor"
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.05), material="floor"
    )
    spec.worldbody.add_light(pos=(0, 0, 6), type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    for index in range(len(motion["labels"])):
        robot = unitree_g1_flat_env_cfg().scene.entities["robot"].spec_fn()
        frame = spec.worldbody.add_frame()
        spec.attach(robot, prefix=f"robot{index}/", frame=frame)
        platform = spec.worldbody.add_body(name=f"platform{index}", mocap=True)
        platform.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=motion["platform_size"] / 2,
            rgba=(0.20, 0.45, 0.85, 1.0),
        )
    return spec.compile()


class Player:
    """Puts the recorded poses of one frame into the scene."""

    def __init__(self, model: mujoco.MjModel, motion):
        self.model, self.motion = model, motion
        self.data = mujoco.MjData(model)
        count = len(motion["labels"])
        # The first robot stands on the left, as in the videos.
        self.shift_y = SPACING_M * ((count - 1) / 2 - np.arange(count))
        self.joints = [
            [
                model.joint(f"robot{index}/{name}").qposadr[0]
                for name in motion["joint_names"]
            ]
            for index in range(count)
        ]
        self.roots = []
        for index in range(count):
            joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
            names = [model.joint(joint).name for joint in joints]
            mine = next(
                joint
                for joint, name in zip(joints, names)
                if name.startswith(f"robot{index}/")
            )
            self.roots.append(model.jnt_qposadr[mine])

    def show(self, frame: int) -> None:
        motion, data = self.motion, self.data
        for index, root in enumerate(self.roots):
            shift = np.array([0.0, self.shift_y[index], 0.0])
            data.qpos[root : root + 3] = motion["root_pos"][frame, index] + shift
            data.qpos[root + 3 : root + 7] = motion["root_quat"][frame, index]
            data.qpos[self.joints[index]] = motion["joint_pos"][frame, index]
            mocap = self.model.body(f"platform{index}").mocapid[0]
            data.mocap_pos[mocap] = motion["platform_pos"][frame, index] + shift
        mujoco.mj_forward(self.model, data)


def set_view(camera: mujoco.MjvCamera, count: int) -> None:
    camera.lookat[:] = (1.4, 0.0, 0.5)
    camera.distance = 3.5 + 2.2 * count
    # From behind the robots, so that left in the file is left in the picture.
    camera.azimuth, camera.elevation = 0.0, -22.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path)
    parser.add_argument("--speed", type=float, default=1.0, help="0.5 is half speed")
    parser.add_argument("--video", type=Path, help="write an MP4, without a window")
    args = parser.parse_args()
    if not args.file.exists():
        parser.error(f"file not found: {args.file}")
    if args.speed <= 0.0:
        parser.error("--speed must be positive")

    with np.load(args.file) as saved:
        motion = {name: saved[name] for name in saved.files}
    fps, num_frames = int(motion["fps"]), len(motion["root_pos"])
    count = len(motion["labels"])
    print(f"{num_frames / fps:.1f} s, from left to right: {', '.join(motion['labels'])}")
    model = build_scene(motion)
    player = Player(model, motion)

    if args.video:
        camera = mujoco.MjvCamera()
        set_view(camera, count)
        images = []
        with mujoco.Renderer(model, VIDEO_HEIGHT, VIDEO_WIDTH) as renderer:
            for frame in range(num_frames):
                player.show(frame)
                renderer.update_scene(player.data, camera)
                images.append(renderer.render())
        args.video.parent.mkdir(parents=True, exist_ok=True)
        write_mp4(args.video, np.stack(images), fps=max(1, round(fps * args.speed)))
        print(f"Saved to {args.video}")
        return

    # The window repeats the recording until it is closed.
    with mujoco.viewer.launch_passive(model, player.data) as viewer:
        set_view(viewer.cam, count)
        start = time.monotonic()
        while viewer.is_running():
            passed = (time.monotonic() - start) * args.speed
            with viewer.lock():
                player.show(int(passed * fps) % num_frames)
            viewer.sync()
            time.sleep(1.0 / fps)


if __name__ == "__main__":
    main()
