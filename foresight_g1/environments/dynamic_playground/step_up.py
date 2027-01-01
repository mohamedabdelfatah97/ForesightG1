"""Step up onto the still platform: observations, rewards, curriculum and scene.

Most robots walk to the platform, step onto it and stand at its centre. The rest
practise ordinary flat-ground walking, so the policy does not forget it. The
platform rises from 2 cm to 10 cm, separately for each robot, as it succeeds.
"""

from dataclasses import dataclass

import mujoco
import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from mjlab.utils.noise import UniformNoiseCfg

from src.tasks.velocity.mdp.rewards import feet_gait

from .commands import StopPointCommand, StopPointCommandCfg
from .static_approach import foresight_g1_static_approach_env_cfg


PLATFORM_LEVELS_M = (0.02, 0.04, 0.06, 0.08, 0.10)
PLATFORM_CENTER_X_M = 2.0
PLATFORM_HALF_SIZE_M = 0.75
PLATFORM_HALF_THICKNESS_M = 0.05

# Flat-ground robots get a platform whose top is this far below the floor.
BURIED_TOP_M = -0.05

# A foot carries weight above this force.
FOOT_DOWN_FORCE_N = 20.0

# Pelvis height when standing, so flat ground reads as zero.
NOMINAL_PELVIS_HEIGHT_M = 0.78


# Commands.


class StepUpCommand(StopPointCommand):
    """Send step-up robots to the platform centre, and the rest anywhere."""

    cfg: "StepUpCommandCfg"

    def __init__(self, cfg: "StepUpCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        num_flat = round(cfg.flat_fraction * self.num_envs)
        self.is_flat = torch.arange(self.num_envs, device=self.device) < num_flat
        self.level = torch.full(
            (self.num_envs,), cfg.start_level, device=self.device, dtype=torch.long
        )
        self.levels_m = torch.tensor(PLATFORM_LEVELS_M, device=self.device)

    @property
    def platform_top(self) -> torch.Tensor:
        """Height of the platform's top above the floor, for every robot."""
        top = self.levels_m[self.level]
        return torch.where(self.is_flat, torch.full_like(top, BURIED_TOP_M), top)

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        self.is_at_point[env_ids] = False
        self.is_holding[env_ids] = False
        self.vel_command_b[env_ids] = 0.0
        return super().reset(env_ids)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        flat_ids = env_ids[self.is_flat[env_ids]]
        if len(flat_ids) > 0:
            UniformVelocityCommand._resample_command(self, flat_ids)

    def _update_command(self) -> None:
        UniformVelocityCommand._update_command(self)
        flat_command = self.vel_command_b.clone()
        super()._update_command()
        self.vel_command_b[self.is_flat] = flat_command[self.is_flat]


@dataclass(kw_only=True)
class StepUpCommandCfg(StopPointCommandCfg):
    # Stop at the platform's centre instead of in front of it.
    standoff_m: float = -PLATFORM_HALF_SIZE_M

    flat_fraction: float = 0.3
    start_level: int = 0

    def build(self, env: ManagerBasedRlEnv) -> StepUpCommand:
        return StepUpCommand(self, env)


# Platform height.


def place_platform_at_level(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg
) -> None:
    """Set each robot's platform height by sinking the platform into the floor."""
    platform = env.scene[asset_cfg.name]
    top = env.command_manager.get_term("twist").platform_top[env_ids]
    pose = platform.data.default_root_state[env_ids, :7].clone()
    pose[:, :3] += env.scene.env_origins[env_ids]
    pose[:, 2] = env.scene.env_origins[env_ids, 2] + top - PLATFORM_HALF_THICKNESS_M
    platform.write_mocap_pose_to_sim(pose, env_ids=env_ids)


def ignore_floor_under_platform(spec: mujoco.MjSpec) -> None:
    """Let the platform sink into the floor without touching it."""
    spec.add_exclude(
        bodyname1="terrain", bodyname2="moving_platform/moving_platform"
    )


def standing_on_platform(env: ManagerBasedRlEnv) -> torch.Tensor:
    """True for step-up robots that are upright near the platform's centre."""
    command = env.command_manager.get_term("twist")
    pelvis = env.scene["robot"].data.root_link_pos_w
    distance = (command.stop_point_w - pelvis[:, :2]).norm(dim=1)
    height = pelvis[:, 2] - env.scene.env_origins[:, 2] - command.platform_top
    return ~command.is_flat & (distance < 0.25) & (height > 0.6)


def platform_height_curriculum(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Raise the platform after a success and lower it after a failure."""
    command = env.command_manager.get_term("twist")
    env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]

    # Judge full episodes and falls only. The very first reset has no episode.
    ids = env_ids[
        ~command.is_flat[env_ids] & (env.episode_length_buf[env_ids] > 0)
    ]
    timed_out = env.termination_manager.time_outs[ids]
    success = timed_out & standing_on_platform(env)[ids]
    top_level = len(PLATFORM_LEVELS_M) - 1
    mastered = success & (command.level[ids] == top_level)
    level = command.level[ids] + torch.where(success, 1, -1)
    # Robots that master the full height go back to a random one, so the lower
    # heights stay in practice.
    level = torch.where(mastered, torch.randint_like(level, top_level + 1), level)
    command.level[ids] = level.clamp(0, top_level)

    step_up = ~command.is_flat
    heights = command.platform_top[step_up]
    return {
        "platform_height_cm": 100.0 * heights.mean(),
        "at_full_height": (command.level[step_up] == top_level).float().mean(),
        "success": success.float().mean() if len(ids) > 0 else torch.zeros(()),
        "standing_still": (
            (timed_out & standing_still(env)[ids]).float().mean()
            if len(ids) > 0
            else torch.zeros(())
        ),
    }


def platform_velocity_under(env: ManagerBasedRlEnv, points: torch.Tensor) -> torch.Tensor:
    """World velocity of the platform under each (x, y) point, zero elsewhere.

    `points` is (robots, points, 2) and the result is (robots, points, 3).
    """
    command = env.command_manager.get_term("twist")
    body = command.platform_body_ids[0]
    platform = command.platform.data
    offset = points - platform.body_link_pos_w[:, body, None, :2]
    over = (offset.abs() < PLATFORM_HALF_SIZE_M).all(dim=-1) & ~command.is_flat[:, None]
    return platform.body_link_lin_vel_w[:, body, None] * over[..., None]


# Observations.


def ground_heights(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """Ground height around the robot. Flat floor reads 0, a step reads positive."""
    data = env.scene[sensor_name].data
    expected_ground = data.pos_w[:, 2:3] - NOMINAL_PELVIS_HEIGHT_M
    heights = (data.hit_pos_w[..., 2] - expected_ground).clamp(-0.3, 0.3)
    return torch.where(data.distances < 0, torch.zeros_like(heights), heights)


# Rewards.


def feet_clearance_over_support(
    env: ManagerBasedRlEnv,
    target_height: float,
    command_name: str,
    command_threshold: float,
    edge_margin_m: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Upstream foot clearance, measured from the floor or the platform.

    The platform counts from slightly before its edge, so a foot is already
    asked to lift while it approaches the step.
    """
    robot = env.scene[asset_cfg.name]
    command = env.command_manager.get_term(command_name)
    foot_pos = robot.data.site_pos_w[:, asset_cfg.site_ids]
    foot_velocity = robot.data.site_lin_vel_w[:, asset_cfg.site_ids]
    foot_velocity = foot_velocity - platform_velocity_under(env, foot_pos[..., :2])
    foot_speed = foot_velocity[..., :2].norm(dim=-1)

    body = command.platform_body_ids[0]
    offset = foot_pos[..., :2] - command.platform.data.body_link_pos_w[:, body, None, :2]
    near = (offset.abs() < PLATFORM_HALF_SIZE_M + edge_margin_m).all(dim=-1)
    support = near * command.platform_top.clamp(min=0.0)[:, None]

    foot_height = foot_pos[..., 2] - env.scene.env_origins[:, 2:3] - support
    cost = ((foot_height - target_height).abs() * foot_speed).sum(dim=1)
    twist = command.command
    active = twist[:, :2].norm(dim=1) + twist[:, 2].abs() > command_threshold
    return cost * active


def feet_stumble(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """Count feet that run into the platform's side."""
    force = env.scene[sensor_name].data.force
    sideways = force[..., :2].norm(dim=-1)
    return ((sideways > 2.0 * force[..., 2].abs()) & (sideways > 5.0)).sum(dim=1).float()


def feet_gait_until_arrival(env: ManagerBasedRlEnv, **params) -> torch.Tensor:
    """Upstream gait reward, but nothing once the robot has arrived.

    Otherwise stepping on the spot next to the stop point earns more than
    standing still on it.
    """
    return feet_gait(env, **params) * ~standing_on_platform(env)


def on_platform_bonus(env: ManagerBasedRlEnv) -> torch.Tensor:
    return standing_on_platform(env).float()


def standing_still(env: ManagerBasedRlEnv) -> torch.Tensor:
    """True for robots that arrived, face forward and have both feet down."""
    is_holding = env.command_manager.get_term("twist").is_holding
    force = env.scene["feet_platform_contact"].data.force
    both_feet_down = (force[..., 2].abs() > FOOT_DOWN_FORCE_N).all(dim=1)
    return standing_on_platform(env) & is_holding & both_feet_down


def standing_still_bonus(env: ManagerBasedRlEnv) -> torch.Tensor:
    return standing_still(env).float()


def is_riding(env: ManagerBasedRlEnv) -> torch.Tensor:
    """True for robots that stand or walk anywhere on their platform."""
    command = env.command_manager.get_term("twist")
    pelvis = env.scene["robot"].data.root_link_pos_w
    offset = (pelvis[:, :2] - command.stop_point_w).abs()
    height = pelvis[:, 2] - env.scene.env_origins[:, 2] - command.platform_top
    force = env.scene["feet_platform_contact"].data.force
    foot_down = (force[..., 2].abs() > FOOT_DOWN_FORCE_N).any(dim=1)
    is_over = (offset < PLATFORM_HALF_SIZE_M).all(dim=1) & (height > 0.6)
    return ~command.is_flat & is_over & foot_down


def riding_bonus(env: ManagerBasedRlEnv, centre_std_m: float) -> torch.Tensor:
    """Half for being on the platform, and up to one closer to its centre."""
    command = env.command_manager.get_term("twist")
    pelvis = env.scene["robot"].data.root_link_pos_w[:, :2]
    distance = (command.stop_point_w - pelvis).norm(dim=1)
    centred = torch.exp(-(distance / centre_std_m).square())
    return is_riding(env) * (0.5 + 0.5 * centred)


def off_platform_cost(env: ManagerBasedRlEnv) -> torch.Tensor:
    """One for every step-up robot that is not on its platform."""
    is_flat = env.command_manager.get_term("twist").is_flat
    return (~is_flat & ~is_riding(env)).float()


# Environment.


def foresight_g1_step_up_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the step-up environment."""

    cfg = foresight_g1_static_approach_env_cfg(play=play)
    cfg.scene.spec_fn = ignore_floor_under_platform
    cfg.episode_length_s = 12.0

    twist_cmd = cfg.commands["twist"]
    ranges = twist_cmd.ranges
    ranges.lin_vel_x = (-0.5, 1.0) if play else (-1.0, 2.0)
    ranges.lin_vel_y = (-0.5, 0.5) if play else (-1.0, 1.0)
    ranges.ang_vel_z = (-0.5, 0.5) if play else (-1.0, 1.0)
    ranges.heading = (-3.14, 3.14)
    cfg.commands["twist"] = StepUpCommandCfg(
        entity_name=twist_cmd.entity_name,
        resampling_time_range=(3.0, 8.0),
        rel_standing_envs=0.05,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=twist_cmd.debug_vis,
        ranges=ranges,
        viz=twist_cmd.viz,
        start_level=len(PLATFORM_LEVELS_M) - 1 if play else 0,
    )

    # Varied starts in front of the platform.
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (-0.5, 0.2),
        "y": (-0.5, 0.5),
        "z": (0.0, 0.0),
        "yaw": (-0.785, 0.785),
    }
    cfg.events["place_platform"] = EventTermCfg(
        func=place_platform_at_level,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("moving_platform")},
    )
    # The velocity ranges above are already the final ones.
    cfg.curriculum = (
        {}
        if play
        else {"platform_height": CurriculumTermCfg(func=platform_height_curriculum)}
    )

    # A grid of rays straight down, 1.6 m long and 1.0 m wide, sees the floor
    # and the platform (geom group 0) but not the robot's own legs.
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        RayCastSensorCfg(
            name="ground_scan",
            frame=ObjRef(type="body", name="pelvis", entity="robot"),
            ray_alignment="yaw",
            pattern=GridPatternCfg(size=(1.6, 1.0), resolution=0.1),
            max_distance=5.0,
            include_geom_groups=(0,),
        ),
    )
    # Added last, so the existing inputs keep their positions.
    for group in ("actor", "critic"):
        cfg.observations[group].terms["ground_heights"] = ObservationTermCfg(
            func=ground_heights,
            params={"sensor_name": "ground_scan"},
            noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
        )

    # Count any surface as ground for contact timing, slip and landing force.
    for sensor in cfg.scene.sensors:
        if sensor.name == "feet_ground_contact":
            sensor.secondary = None

    clearance = cfg.rewards["foot_clearance"]
    clearance.func = feet_clearance_over_support
    clearance.params["edge_margin_m"] = 0.15
    cfg.rewards["foot_stumble"] = RewardTermCfg(
        func=feet_stumble,
        weight=-1.0,
        params={"sensor_name": "feet_platform_contact"},
    )
    cfg.rewards["foot_gait"].func = feet_gait_until_arrival
    cfg.rewards["on_platform"] = RewardTermCfg(func=on_platform_bonus, weight=1.0)
    cfg.rewards["standing_still"] = RewardTermCfg(
        func=standing_still_bonus, weight=1.0
    )

    return cfg
