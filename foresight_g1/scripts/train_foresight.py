"""Train G1 on faster platforms, knowing more or less about where they will be.

    python -m foresight_g1.scripts.train_foresight predictive
    python -m foresight_g1.scripts.train_foresight reactive
    python -m foresight_g1.scripts.train_foresight plain

All continue from the newest model that was trained on the robot's own sensors, for the
same number of rounds and with the same rewards, robots and platforms, up to 2 m/s. All
have the same new inputs, about the platform's next second:

- predictive: from the rhythm that G1 has learned, so it knows about the next turn
- reactive: from the platform's present speed, as if that never changed
- plain: always zero, to see what the training does without any extra knowledge

With the usual scoring, staying off a fast platform earned more than trying to ride it,
so G1 learned to stay off. Here riding earns points anywhere on the platform, and
staying off costs points. The random movements that G1 tries out also shrink during the
training, because they made fast platforms almost impossible to ride.

Checkpoints and TensorBoard logs go to logs/foresight_predictive/,
logs/foresight_reactive/ and logs/foresight_plain/. `check_foresight` compares them.
"""

import sys

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from foresight_g1.environments.dynamic_playground.moving_step_up import (
    SPEED_LEVELS_MPS,
)
from foresight_g1.environments.dynamic_playground.step_up import (
    off_platform_cost,
    riding_bonus,
)
from foresight_g1.scripts.check_approach import PROJECT_ROOT
from foresight_g1.scripts.train_moving_step_up import PLATFORM_MOTION_STD, TASK_ID
from foresight_g1.scripts.train_sensor_step_up import SensorEnv, add_sensors
from foresight_g1.scripts.train_step_up import newest_model, parse_args, train
from foresight_g1.sensors.sensor_policy import AHEAD_SOURCES, add_platform_ahead

FASTER_LEVELS_MPS = (1.4, 1.6, 1.8, 2.0)

# At the end of the training, random movements have this share of their first size.
LAST_RANDOM_SHARE = 0.5


class PredictiveEnv(SensorEnv):
    ahead = "predictive"


class ReactiveEnv(SensorEnv):
    ahead = "reactive"


class PlainEnv(SensorEnv):
    ahead = "plain"


WRAPPERS = {env.ahead: env for env in (PredictiveEnv, ReactiveEnv, PlainEnv)}


def change_cfg(cfg: ManagerBasedRlEnvCfg) -> None:
    # This starts at 1.2 m/s, the fastest platform that the first model rides.
    add_sensors(cfg)
    cfg.commands["twist"].speed_levels_mps = SPEED_LEVELS_MPS + FASTER_LEVELS_MPS
    add_platform_ahead(cfg)
    cfg.rewards["riding"] = RewardTermCfg(
        func=riding_bonus, weight=3.0, params={"centre_std_m": 0.3}
    )
    cfg.rewards["off_platform"] = RewardTermCfg(func=off_platform_cost, weight=-1.0)


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in AHEAD_SOURCES:
        sys.exit(f"Say which version to train: {', '.join(AHEAD_SOURCES)}")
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
        wrapper=WRAPPERS[version],
        last_random_share=LAST_RANDOM_SHARE,
    )


if __name__ == "__main__":
    main()
