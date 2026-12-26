"""Still-platform approach: a controlled version of the Dynamic Playground.

The platform stays at x = 2 m, G1 always starts at the origin facing it, and
the velocity command is fixed. The policy's observations are unchanged, so the
flat-ground checkpoint loads as it is.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from .env_cfg import foresight_g1_dynamic_env_cfg
from .events import move_platform_sinusoidal


FORWARD_SPEED_MPS = 0.5


def foresight_g1_static_approach_env_cfg(
    play: bool = True,
) -> ManagerBasedRlEnvCfg:
    """Create the still-platform approach environment."""

    cfg = foresight_g1_dynamic_env_cfg(play=play)

    # Hold the platform still. The reset event also places it correctly in
    # every parallel environment before the first physics step.
    platform_params = {
        **cfg.events["move_platform"].params,
        "amplitude_m": 0.0,
    }
    cfg.events["move_platform"].params = platform_params
    cfg.events["place_platform"] = EventTermCfg(
        func=move_platform_sinusoidal,
        mode="reset",
        params={
            **platform_params,
            "asset_cfg": SceneEntityCfg("moving_platform"),
        },
    )

    # Always command straight-ahead walking.
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.rel_standing_envs = 0.0
    twist_cmd.heading_command = False
    # mjlab rejects a heading range when heading control is off.
    twist_cmd.ranges.heading = None
    twist_cmd.ranges.lin_vel_x = (FORWARD_SPEED_MPS, FORWARD_SPEED_MPS)
    twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
    twist_cmd.ranges.ang_vel_z = (0.0, 0.0)

    # Start at the origin, facing the platform (+X).
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
        "z": (0.0, 0.0),
        "yaw": (0.0, 0.0),
    }

    # The upstream foot sensor only sees the ground, so add one for the
    # platform. Nothing in the policy's observations or rewards reads it.
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        ContactSensorCfg(
            name="feet_platform_contact",
            primary=ContactMatch(
                mode="subtree",
                pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
                entity="robot",
            ),
            secondary=ContactMatch(
                mode="body",
                pattern="moving_platform",
                entity="moving_platform",
            ),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            # Keep every physics substep, so short toe strikes are not missed.
            history_length=cfg.decimation,
        ),
    )

    return cfg
