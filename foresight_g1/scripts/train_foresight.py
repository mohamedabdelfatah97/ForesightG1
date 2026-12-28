"""Train G1 on faster platforms, with or without knowing where the platform will be.

    python -m foresight_g1.scripts.train_foresight predictive
    python -m foresight_g1.scripts.train_foresight reactive

Both continue from the newest model that was trained on the robot's own sensors, for the
same number of rounds and with the same rewards, robots and platforms, up to 2 m/s. Both
get the same new inputs, about the platform's next second:

- predictive: from the rhythm that G1 has learned, so it knows about the next turn
- reactive: from the platform's present speed, as if that never changed

Checkpoints and TensorBoard logs go to logs/foresight_predictive/ and
logs/foresight_reactive/. `check_foresight` compares the two.
"""

import sys

from mjlab.envs import ManagerBasedRlEnvCfg

from foresight_g1.environments.dynamic_playground.moving_step_up import (
    SPEED_LEVELS_MPS,
)
from foresight_g1.scripts.check_approach import PROJECT_ROOT
from foresight_g1.scripts.train_moving_step_up import PLATFORM_MOTION_STD, TASK_ID
from foresight_g1.scripts.train_sensor_step_up import SensorEnv, add_sensors
from foresight_g1.scripts.train_step_up import newest_model, parse_args, train
from foresight_g1.sensors.sensor_policy import add_platform_ahead

VERSIONS = ("predictive", "reactive")
FASTER_LEVELS_MPS = (1.4, 1.6, 1.8, 2.0)


class PredictiveEnv(SensorEnv):
    foresight = True


class ReactiveEnv(SensorEnv):
    foresight = False


def change_cfg(cfg: ManagerBasedRlEnvCfg) -> None:
    # This starts at 1.2 m/s, the fastest platform that the first model rides.
    add_sensors(cfg)
    cfg.commands["twist"].speed_levels_mps = SPEED_LEVELS_MPS + FASTER_LEVELS_MPS
    add_platform_ahead(cfg)


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in VERSIONS:
        sys.exit(f"Say which version to train: {' or '.join(VERSIONS)}")
    version = sys.argv.pop(1)
    args = parse_args(
        description=f"Train the {version} version on platforms up to 2 m/s.",
        checkpoint=newest_model("sensor_step_up"),
        iterations=500,
        output=PROJECT_ROOT / "logs" / f"foresight_{version}",
        num_envs=2048,
    )
    train(
        TASK_ID,
        args,
        new_input_std=PLATFORM_MOTION_STD,
        change_cfg=change_cfg,
        wrapper=PredictiveEnv if version == "predictive" else ReactiveEnv,
    )


if __name__ == "__main__":
    main()
