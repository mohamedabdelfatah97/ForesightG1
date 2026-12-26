"""ForesightG1 dynamic playground environment."""

import mujoco

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from src.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg

from .events import move_platform_sinusoidal


def get_platform_spec() -> mujoco.MjSpec:
    """Create the ForesightG1 moving platform.

    The platform slides on a joint, so it has a real velocity and friction
    carries whatever stands on it. A mocap body has no velocity in MuJoCo and
    would slide away underneath its load.
    """

    spec = mujoco.MjSpec()

    body = spec.worldbody.add_body(
        name="moving_platform",
        gravcomp=1.0,
    )

    body.add_joint(
        name="moving_platform_slide",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=(0.0, 1.0, 0.0),
    )

    body.add_geom(
        name="moving_platform_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,

        # MuJoCo box sizes are HALF-extents:
        # 1.5 m x 1.5 m platform with its top at z = 0.10 m. The underside
        # sits 2 mm above the floor so the two never rub.
        size=(0.75, 0.75, 0.049),
        pos=(0.0, 0.0, 0.001),

        # Heavy enough that a robot on top does not disturb its motion.
        mass=1000.0,

        rgba=(0.20, 0.45, 0.85, 1.0),
    )

    return spec


def foresight_g1_dynamic_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create ForesightG1 Dynamic Playground."""

    # Reuse the already validated Unitree G1 flat locomotion environment.
    cfg = unitree_g1_flat_env_cfg(play=play)

    platform_cfg = EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            # Center of platform.
            # Top surface is therefore z = 0.10 m.
            pos=(2.0, 0.0, 0.05),
        ),
        spec_fn=get_platform_spec,
    )

    # Preserve the existing G1 entity and add our platform.
    assert cfg.scene.entities is not None
    cfg.scene.entities = {
        **cfg.scene.entities,
        "moving_platform": platform_cfg,
    }

    # Move the platform sinusoidally along the world Y axis.
    #
    # Center:    (2.0, 0.0, 0.05)
    # Amplitude: +/- 0.75 m
    # Period:    4 seconds
    cfg.events["move_platform"] = EventTermCfg(
        func=move_platform_sinusoidal,
        mode="step",
        params={
            "asset_cfg": SceneEntityCfg("moving_platform"),
            "amplitude_m": 0.75,
            "period_s": 4.0,
        },
    )

    # Put the platform's base in the right place in every environment.
    cfg.events["place_platform"] = EventTermCfg(
        func=envs_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {},
            "asset_cfg": SceneEntityCfg("moving_platform"),
        },
    )

    return cfg
