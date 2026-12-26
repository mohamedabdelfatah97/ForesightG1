"""Stop just before the still platform, from varied start poses."""

from mjlab.envs import ManagerBasedRlEnvCfg

from .commands import StopPointCommandCfg
from .static_approach import foresight_g1_static_approach_env_cfg


def foresight_g1_stop_at_edge_env_cfg(
    play: bool = True,
) -> ManagerBasedRlEnvCfg:
    """Create the stop-at-edge environment."""

    cfg = foresight_g1_static_approach_env_cfg(play=play)

    # Same command name and size as before, so the checkpoint still loads.
    twist_cmd = cfg.commands["twist"]
    cfg.commands["twist"] = StopPointCommandCfg(
        entity_name=twist_cmd.entity_name,
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=twist_cmd.debug_vis,
        ranges=twist_cmd.ranges,
        viz=twist_cmd.viz,
    )

    # Vary the start, so the controller has to steer and not just brake.
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (-0.5, 0.2),
        "y": (-0.5, 0.5),
        "z": (0.0, 0.0),
        "yaw": (-0.785, 0.785),
    }

    return cfg
