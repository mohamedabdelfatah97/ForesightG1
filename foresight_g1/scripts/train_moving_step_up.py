"""Train G1 to step onto a moving platform, starting from the step-up model.

    python -m foresight_g1.scripts.train_moving_step_up
    python -m foresight_g1.scripts.train_moving_step_up --resume <model>

Checkpoints and TensorBoard logs go to logs/moving_step_up/. The step-up model
is only read, never changed.
"""

from foresight_g1.scripts.check_approach import PROJECT_ROOT
from foresight_g1.scripts.train_step_up import newest_model, parse_args, train


TASK_ID = "ForesightG1-MovingStepUp-v1"

# Typical size of the critic's new inputs, in m/s and m.
PLATFORM_MOTION_STD = 0.5


def main() -> None:
    args = parse_args(
        description=__doc__.splitlines()[0],
        checkpoint=newest_model("step_up"),
        iterations=1000,
        output=PROJECT_ROOT / "logs" / "moving_step_up",
    )
    train(TASK_ID, args, new_input_std=PLATFORM_MOTION_STD)


if __name__ == "__main__":
    main()
