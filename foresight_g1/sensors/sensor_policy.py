"""Runs a trained model on what the G1 itself measures and works out.

In training, the model's inputs come straight from the simulator. Here every one of
them is rebuilt from the robot's own sensors:

- turning rate, joint angles and joint speeds: the IMU and the joint encoders
- tilt: `BodyStateEstimator`
- steering command and ground heights: `PlatformTracker`

The step rhythm and the last action are the controller's own, so they stay.
"""

import torch

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.velocity import mdp
from mjlab.utils.lab_api.math import quat_apply_inverse, wrap_to_pi

from foresight_g1.environments.dynamic_playground.commands import steer
from foresight_g1.environments.dynamic_playground.step_up import (
    NOMINAL_PELVIS_HEIGHT_M,
    PLATFORM_HALF_SIZE_M,
)

from .body_state import BodyStateEstimator, heading_of
from .platform_tracker import PlatformTracker
from .readings import SensorReadings

INPUTS = (
    "base_ang_vel",
    "projected_gravity",
    "command",
    "phase",
    "joint_pos",
    "joint_vel",
    "actions",
    "ground_heights",
)


def turn_by(points: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Turn (robots, points, 2) into a frame that is itself turned by `angle`."""
    cosine, sine = angle.cos()[:, None], angle.sin()[:, None]
    x, y = points.unbind(dim=-1)
    return torch.stack([cosine * x + sine * y, cosine * y - sine * x], dim=-1)


class SensorPolicy:
    """Calls the model with sensor-based inputs. Call `update` after every step."""

    def __init__(self, env: RslRlVecEnvWrapper, policy=None):
        self.env, self.policy = env.unwrapped, policy
        self.readings = SensorReadings(self.env)
        self.body = BodyStateEstimator(self.env, self.readings)
        self.tracker = PlatformTracker(self.env, self.readings, self.body)
        num_robots, device = self.env.num_envs, self.env.device
        self.is_at_point = torch.zeros(num_robots, dtype=torch.bool, device=device)
        self.is_holding = self.is_at_point.clone()
        self.command = torch.zeros(num_robots, 3, device=device)

        manager = self.env.observation_manager
        names = tuple(manager.active_terms["actor"])
        if names != INPUTS:
            raise ValueError(f"unexpected model inputs: {names}")
        self.sizes = [shape[0] for shape in manager.group_obs_term_dim["actor"]]
        self.uses_sensors = torch.ones(
            num_robots, sum(self.sizes), dtype=torch.bool, device=device
        )
        scan = next(
            sensor
            for sensor in self.env.cfg.scene.sensors
            if sensor.name == "ground_scan"
        )
        self.grid = scan.pattern.generate_rays(None, device)[0][:, :2]

    def keep_exact(self, robots: torch.Tensor, names: tuple[str, ...]) -> None:
        """Give these robots the simulator's exact values for some inputs."""
        columns = self.uses_sensors.split(self.sizes, dim=1)
        for name in names:
            columns[INPUTS.index(name)][robots] = False

    def update(self, was_reset: torch.Tensor | None = None) -> None:
        """Take new measurements and steer towards where the platform seems to be."""
        self.readings.update(was_reset)
        state = self.body.update(was_reset)
        estimate = self.tracker.update(was_reset)
        if was_reset is not None:
            self.is_at_point &= ~was_reset
            self.is_holding &= ~was_reset

        # Face along the platform's sides, whichever was closest at the start.
        heading = heading_of(state.quat)
        self.command, is_at_point, is_holding = steer(
            self.env.command_manager.get_term("twist").cfg,
            turn_by(estimate.centre[:, None], heading)[:, 0],
            wrap_to_pi(estimate.heading - heading),
            self.is_at_point,
            self.is_holding,
        )
        # Stand still until the platform has been seen.
        self.command = self.command * estimate.found[:, None]
        self.is_at_point = is_at_point & estimate.found
        self.is_holding = is_holding & estimate.found

    def __call__(self, observations) -> torch.Tensor:
        return self.policy(self.observe(observations))

    def observe(self, observations):
        """Replace the model's exact inputs with the sensor-based ones."""
        observations = observations.clone(recurse=False)
        observations["actor"] = torch.where(
            self.uses_sensors, self.inputs(), observations["actor"]
        )
        return observations

    def inputs(self) -> torch.Tensor:
        """The model's inputs, in the order of `INPUTS`."""
        env, state = self.env, self.body.state
        robot = env.scene["robot"].data
        return torch.cat(
            [
                self.readings.imu("pelvis", "gyro"),
                quat_apply_inverse(state.quat, -self.body.up),
                self.command,
                self._phase(),
                self.readings.joint_angles() - robot.default_joint_pos,
                self.readings.joint_speeds() - robot.default_joint_vel,
                mdp.last_action(env),
                self.ground_heights(),
            ],
            dim=-1,
        )

    def _phase(self) -> torch.Tensor:
        """The step rhythm: a clock that rests while the robot stands."""
        cfg = self.env.cfg.observations["actor"].terms["phase"]
        time_s = self.env.episode_length_buf * self.env.step_dt
        angle = 2.0 * torch.pi * (time_s / cfg.params["period"] % 1.0)
        clock = torch.stack([angle.sin(), angle.cos()], dim=-1)
        return clock * (self.command.norm(dim=-1) >= 0.1)[:, None]

    def ground_heights(self) -> torch.Tensor:
        """What the ground scan would show if the platform is where G1 thinks."""
        estimate = self.tracker.estimate
        # Compare the grid with the centre along the platform's own sides.
        to_platform = estimate.heading - heading_of(self.body.state.quat)
        points = turn_by(self.grid.expand(len(to_platform), -1, 2), to_platform)
        centre = turn_by(estimate.centre[:, None], estimate.heading)
        on_platform = ((points - centre).abs() < PLATFORM_HALF_SIZE_M).all(dim=-1)
        on_platform &= estimate.found[:, None]
        floor = self.tracker.floor + NOMINAL_PELVIS_HEIGHT_M
        heights = floor[:, None] + estimate.height[:, None] * on_platform
        return heights.clamp(-0.3, 0.3)
