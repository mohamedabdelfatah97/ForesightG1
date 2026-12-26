"""Contact test scene: G1 and a loose box standing on the platform."""

import mujoco

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from .static_approach import foresight_g1_static_approach_env_cfg


BOX_MASS_KG = 5.0
BOX_HALF_SIZE_M = 0.10
PLATFORM_TOP_Z_M = 0.10


def get_load_box_spec() -> mujoco.MjSpec:
    """Create a loose box for the platform to carry."""

    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="load_box")
    body.add_freejoint(name="load_box_joint")
    body.add_geom(
        name="load_box_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(BOX_HALF_SIZE_M,) * 3,
        mass=BOX_MASS_KG,
        rgba=(0.90, 0.55, 0.15, 1.0),
    )
    return spec


def foresight_g1_contact_test_env_cfg(
    play: bool = True,
) -> ManagerBasedRlEnvCfg:
    """Create the contact test environment. The platform starts still."""

    cfg = foresight_g1_static_approach_env_cfg(play=play)

    cfg.scene.entities = {
        **cfg.scene.entities,
        "load_box": EntityCfg(
            init_state=EntityCfg.InitialStateCfg(
                pos=(2.55, 0.0, PLATFORM_TOP_Z_M + BOX_HALF_SIZE_M),
            ),
            spec_fn=get_load_box_spec,
        ),
    }
    cfg.events["place_box"] = EventTermCfg(
        func=envs_mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {}, "asset_cfg": SceneEntityCfg("load_box")},
    )
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        ContactSensorCfg(
            name="box_platform_contact",
            primary=ContactMatch(mode="body", pattern="load_box", entity="load_box"),
            secondary=ContactMatch(
                mode="body",
                pattern="moving_platform",
                entity="moving_platform",
            ),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
        ),
    )

    # G1 starts on top of the platform and is told to stand still.
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (1.7, 1.7),
        "z": (PLATFORM_TOP_Z_M, PLATFORM_TOP_Z_M),
    }
    cfg.commands["twist"].ranges.lin_vel_x = (0.0, 0.0)

    return cfg
