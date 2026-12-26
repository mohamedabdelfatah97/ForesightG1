"""ForesightG1 Dynamic Playground task registration."""

from mjlab.tasks.registry import register_mjlab_task

from src.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .contact_test import foresight_g1_contact_test_env_cfg
from .env_cfg import foresight_g1_dynamic_env_cfg
from .moving_step_up import foresight_g1_moving_step_up_env_cfg
from .static_approach import foresight_g1_static_approach_env_cfg
from .step_up import foresight_g1_step_up_env_cfg
from .stop_at_edge import foresight_g1_stop_at_edge_env_cfg


register_mjlab_task(
    task_id="ForesightG1-Dynamic-v1",
    env_cfg=foresight_g1_dynamic_env_cfg(),
    play_env_cfg=foresight_g1_dynamic_env_cfg(play=True),
    rl_cfg=unitree_g1_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="ForesightG1-StaticApproach-v1",
    env_cfg=foresight_g1_static_approach_env_cfg(play=False),
    play_env_cfg=foresight_g1_static_approach_env_cfg(play=True),
    rl_cfg=unitree_g1_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="ForesightG1-StopAtEdge-v1",
    env_cfg=foresight_g1_stop_at_edge_env_cfg(play=False),
    play_env_cfg=foresight_g1_stop_at_edge_env_cfg(play=True),
    rl_cfg=unitree_g1_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="ForesightG1-ContactTest-v1",
    env_cfg=foresight_g1_contact_test_env_cfg(play=False),
    play_env_cfg=foresight_g1_contact_test_env_cfg(play=True),
    rl_cfg=unitree_g1_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="ForesightG1-StepUp-v1",
    env_cfg=foresight_g1_step_up_env_cfg(play=False),
    play_env_cfg=foresight_g1_step_up_env_cfg(play=True),
    rl_cfg=unitree_g1_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="ForesightG1-MovingStepUp-v1",
    env_cfg=foresight_g1_moving_step_up_env_cfg(play=False),
    play_env_cfg=foresight_g1_moving_step_up_env_cfg(play=True),
    rl_cfg=unitree_g1_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
