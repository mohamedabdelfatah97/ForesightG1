"""Save the movements of G1 and its platform to a file, next to every video.

The file is a NumPy .npz, so any program can read it without our simulation or the
trained model. With T video frames and R robots (one per panel), it holds:

    fps            frames per second
    labels         (R,)        what each robot shows, as in the video
    num_frames     (R,)        frames before the end or a fall. After that, the last
                               one repeats
    fell           (R,)        whether the robot fell
    joint_names    (J,)        the order of the joints
    joint_pos      (T, R, J)   joint angles in rad
    root_pos       (T, R, 3)   pelvis position in m, z up, floor at z = 0
    root_quat      (T, R, 4)   pelvis rotation as w, x, y, z
    platform_pos   (T, R, 3)   centre of the platform's box
    platform_size  (3,)        full size of the box
    info           ()          models, platform speed and seed, as JSON text

Every robot has its own platform and starts near the same point. `replay_motion` plays
a file back.
"""

import json
from pathlib import Path

import mujoco
import numpy as np

from mjlab.envs import ManagerBasedRlEnv


class MotionRecorder:
    """Records the first robot of an environment, for one or more runs in a row."""

    def __init__(self, env: ManagerBasedRlEnv):
        self.env = env
        self.robot = env.scene["robot"]
        self.platform = env.scene["moving_platform"]
        # Its first body is a base that stands still.
        self.platform_body = self.platform.find_bodies("moving_platform")[0][0]
        model = env.sim.mj_model
        geom = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "moving_platform/moving_platform_geom"
        )
        self.geom_offset = np.array(model.geom_pos[geom])
        self.platform_size = 2.0 * np.array(model.geom_size[geom])
        self.labels: list[str] = []
        self.fell: list[bool] = []
        self.runs: list[dict[str, list[np.ndarray]]] = []

    def start(self, label: str) -> None:
        self.labels.append(label)
        self.runs.append(
            {name: [] for name in ("joint_pos", "root_pos", "root_quat", "platform_pos")}
        )

    def store(self) -> None:
        """Add the present moment. Call it once per video frame."""
        robot, platform = self.robot.data, self.platform.data
        origin = self.env.scene.env_origins[0]
        centre = platform.body_link_pos_w[0, self.platform_body] - origin
        for name, value in (
            ("joint_pos", robot.joint_pos[0]),
            ("root_pos", robot.root_link_pos_w[0] - origin),
            ("root_quat", robot.root_link_quat_w[0]),
            ("platform_pos", centre + centre.new_tensor(self.geom_offset)),
        ):
            self.runs[-1][name].append(value.cpu().numpy().copy())

    def finish(self, fell: bool) -> None:
        self.fell.append(fell)

    def save(self, path: Path, **info) -> None:
        lengths = [len(run["joint_pos"]) for run in self.runs]
        longest = max(lengths)

        def stack(name: str) -> np.ndarray:
            runs = [np.stack(run[name]) for run in self.runs]
            rest = [longest - len(run) for run in runs]
            runs = [
                np.concatenate([run, np.repeat(run[-1:], more, axis=0)])
                for run, more in zip(runs, rest)
            ]
            return np.stack(runs, axis=1).astype(np.float32)

        np.savez_compressed(
            path,
            fps=round(1.0 / self.env.step_dt),
            labels=np.array(self.labels),
            num_frames=np.array(lengths),
            fell=np.array(self.fell),
            joint_names=np.array(self.robot.joint_names),
            platform_size=self.platform_size.astype(np.float32),
            info=json.dumps(info),
            **{name: stack(name) for name in self.runs[0]},
        )
