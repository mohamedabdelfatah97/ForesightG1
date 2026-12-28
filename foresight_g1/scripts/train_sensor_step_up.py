"""Train G1 to step onto the moving platform with only its own sensors.

    python -m foresight_g1.scripts.train_sensor_step_up
    python -m foresight_g1.scripts.train_sensor_step_up --resume <model>

It continues from the newest moving-platform model. The task and its rewards stay the
same, but the model now gets what the IMU, joint encoders, depth camera and LiDAR
tell it, with all their delays and errors. The critic, which is not used after
training, still sees the exact values.

Checkpoints and TensorBoard logs go to logs/sensor_step_up/. The model that it starts
from is only read, never changed.
"""

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper

from foresight_g1.environments.dynamic_playground.moving_step_up import (
    SPEED_LEVELS_MPS,
)
from foresight_g1.scripts.check_approach import PROJECT_ROOT
from foresight_g1.scripts.train_moving_step_up import PLATFORM_MOTION_STD, TASK_ID
from foresight_g1.scripts.train_step_up import newest_model, parse_args, train
from foresight_g1.sensors.g1_sensors import add_g1_sensors
from foresight_g1.sensors.sensor_policy import INPUTS, SensorPolicy

CAMERA_HEIGHT_PX = 36
LIDAR_POINTS = 2000

# One robot in this many keeps the exact inputs, so the model does not forget them.
EXACT_EVERY = 5


class SensorEnv(RslRlVecEnvWrapper):
    """The training environment, seen through the robot's own sensors."""

    foresight = True

    def __init__(self, env: ManagerBasedRlEnv, clip_actions: float | None = None):
        super().__init__(env, clip_actions)
        self.sensors = SensorPolicy(self, foresight=self.foresight)
        index = torch.arange(self.num_envs, device=self.device)
        self.sensors.keep_exact(index % EXACT_EVERY == 0, INPUTS)
        # Flat-ground robots have no platform to walk to. They follow random commands.
        is_flat = self.unwrapped.command_manager.get_term("twist").is_flat
        self.sensors.keep_exact(is_flat, ("command", "phase"))

    def get_observations(self):
        observations = super().get_observations()
        if self.sensors.readings.step < 0:
            self.sensors.update()
        return self.sensors.observe(observations)

    def step(self, actions: torch.Tensor):
        observations, rewards, dones, extras = super().step(actions)
        self.sensors.update(dones.bool())
        return self.sensors.observe(observations), rewards, dones, extras


def add_sensors(cfg: ManagerBasedRlEnvCfg) -> None:
    # Nothing here uses the colour camera, so keep its image tiny.
    add_g1_sensors(cfg, CAMERA_HEIGHT_PX, 4, LIDAR_POINTS)
    # The starting model already rides the fastest platform.
    cfg.commands["twist"].start_speed_level = len(SPEED_LEVELS_MPS) - 1


def main() -> None:
    args = parse_args(
        description=__doc__.splitlines()[0],
        checkpoint=newest_model("moving_step_up"),
        iterations=500,
        output=PROJECT_ROOT / "logs" / "sensor_step_up",
        num_envs=2048,
    )
    train(
        TASK_ID,
        args,
        new_input_std=PLATFORM_MOTION_STD,
        change_cfg=add_sensors,
        wrapper=SensorEnv,
    )


if __name__ == "__main__":
    main()
