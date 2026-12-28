"""How the G1 works out its own tilt, foot contacts and movement.

It uses only what the real robot has: the pelvis IMU, the joint encoders, the motor
torques, and the lengths and weights of its own body parts.

- Tilt and heading: the gyro is integrated. The floor that the LiDAR sees corrects
  the tilt, through `correct_tilt`. Without it, gravity in the accelerometer does so
  slowly, but a platform that speeds up also pushes on the accelerometer. Nothing
  corrects the heading, so it drifts.
- Foot contact: the leg's motor torques, minus those that hold the leg itself up,
  give the force on the foot.
- Movement: a foot that carries weight stands still on its support, so the pelvis
  moves opposite to that foot. This gives the speed relative to whatever the robot
  stands on. On a moving platform that is the platform, not the floor.
"""

from dataclasses import dataclass

import mujoco
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_from_angle_axis,
    quat_mul,
)

from .readings import SensorReadings

GRAVITY_MPS2 = 9.81
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
# The middle of the sole, below the ankle.
SOLE_M = (0.04, 0.0, -0.035)

# Long, because a platform that speeds up and slows down also pushes on the
# accelerometer. Over one slide to and fro, that averages out.
TILT_CORRECTION_TIME_S = 8.0
# The accelerometer takes over again when the floor has not been seen for this long.
FLOOR_TILT_VALID_S = 0.5
# A foot counts as down above the first force, and as lifted below the second.
FOOT_FORCE_ON_N = 60.0
FOOT_FORCE_OFF_N = 20.0
# Swinging a leg also takes torque, which looks like force on the foot. Both limits
# rise with the feet's speed relative to each other.
FOOT_FORCE_PER_SPEED = 30.0
# How quickly the speed follows the legs. The accelerometer fills in between.
SPEED_CORRECTION_TIME_S = 0.05


def heading_of(quat: torch.Tensor) -> torch.Tensor:
    """Direction of the robot's front, seen from above, in rad."""
    forward = quat_apply(quat, quat.new_tensor([[1.0, 0.0, 0.0]]).expand(len(quat), 3))
    return torch.atan2(forward[:, 1], forward[:, 0])


class Limb:
    """A row of joints from the pelvis to one body part."""

    def __init__(
        self, model: mujoco.MjModel, joint_names: list[str], end: str, device: str
    ):
        def tensor(values) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.float32, device=device)

        chain = []
        body = model.body(f"robot/{end}").id
        pelvis = model.body("robot/pelvis").id
        while body != pelvis:
            chain.insert(0, body)
            body = model.body_parentid[body]
        joints = [model.body_jntadr[body] for body in chain]
        self.positions = tensor(model.body_pos[chain])
        self.rotations = matrix_from_quat(tensor(model.body_quat[chain]))
        self.axes = tensor(model.jnt_axis[joints])
        self.masses = tensor(model.body_mass[chain])
        self.mass_centres = tensor(model.body_ipos[chain])
        names = [model.joint(joint).name.removeprefix("robot/") for joint in joints]
        self.joint_names = names
        self.columns = [joint_names.index(name) for name in names]

    def poses(self, angles: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return the end's position and rotation, and every joint's origin, axis
        and mass centre. Everything is in the pelvis frame."""
        num_robots = len(angles)
        position = torch.zeros(num_robots, 3, device=angles.device)
        rotation = torch.eye(3, device=angles.device).expand(num_robots, 3, 3)
        origins, axes, centres = [], [], []
        for index, column in enumerate(self.columns):
            position = position + rotation @ self.positions[index]
            rotation = rotation @ self.rotations[index]
            axis = self.axes[index].expand(num_robots, 3)
            origins.append(position)
            axes.append((rotation @ axis[..., None])[..., 0])
            turn = quat_from_angle_axis(angles[:, column], axis)
            rotation = rotation @ matrix_from_quat(turn)
            centres.append(position + rotation @ self.mass_centres[index])
        return (
            position,
            rotation,
            torch.stack(origins, 1),
            torch.stack(axes, 1),
            torch.stack(centres, 1),
        )


class Leg(Limb):
    def solve(
        self, angles: torch.Tensor, up: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the sole's position, its Jacobian and the leg's holding torques.

        Everything is in the pelvis frame. The Jacobian is (robots, 6, joints),
        with the sole's velocity in the first three rows and its turning rate in
        the others. `up` points away from gravity.
        """
        position, rotation, origins, axes, centres = self.poses(angles)
        sole = position + rotation @ rotation.new_tensor(SOLE_M)
        jacobian = torch.cat(
            [torch.cross(axes, sole[:, None] - origins, dim=-1), axes], dim=-1
        ).transpose(1, 2)
        holding = torch.zeros(axes.shape[:2], device=angles.device)
        for body in range(axes.shape[1]):
            # Only the joints between the pelvis and this body carry it.
            arm = torch.cross(
                axes[:, : body + 1],
                centres[:, body, None] - origins[:, : body + 1],
                dim=-1,
            )
            holding[:, : body + 1] += (
                self.masses[body] * GRAVITY_MPS2 * (arm @ up[..., None])[..., 0]
            )
        return sole, jacobian, holding


@dataclass
class BodyState:
    """The robot's own estimate. Its level frame starts out facing forward."""

    quat: torch.Tensor
    """(robots, 4): turns pelvis directions into the level frame."""
    foot_force: torch.Tensor
    """(robots, 2): upward force on the left and right foot, in N."""
    foot_down: torch.Tensor
    """(robots, 2): whether each foot carries weight."""
    foot_pos: torch.Tensor
    """(robots, 2, 3): the soles relative to the pelvis, in the level frame."""
    velocity: torch.Tensor
    """(robots, 3): pelvis speed relative to its support, in the level frame."""
    acceleration: torch.Tensor
    """(robots, 3): what the accelerometer feels, without gravity, in the level frame."""
    position: torch.Tensor
    """(robots, 3): distance moved relative to the support, in the level frame."""


class BodyStateEstimator:
    """Estimates the state of all robots. Call `update` after every step."""

    def __init__(self, env: ManagerBasedRlEnv, readings: SensorReadings):
        self.readings = readings
        self.step_dt = env.step_dt
        robot = env.scene["robot"]
        self.legs = [
            Leg(env.sim.mj_model, list(robot.joint_names), foot, env.device)
            for foot in FOOT_BODIES
        ]
        motors = list(robot.actuator_names)
        self.motor_columns = [
            [motors.index(name) for name in leg.joint_names] for leg in self.legs
        ]
        num_robots, device = env.num_envs, env.device
        self.up = torch.tensor([0.0, 0.0, 1.0], device=device).expand(num_robots, 3)
        self.since_floor_s = torch.zeros(num_robots, device=device)
        self.state = BodyState(
            quat=torch.zeros(num_robots, 4, device=device),
            foot_force=torch.zeros(num_robots, 2, device=device),
            foot_down=torch.ones(num_robots, 2, dtype=torch.bool, device=device),
            foot_pos=torch.zeros(num_robots, 2, 3, device=device),
            velocity=torch.zeros(num_robots, 3, device=device),
            acceleration=torch.zeros(num_robots, 3, device=device),
            position=torch.zeros(num_robots, 3, device=device),
        )
        self.reset(torch.ones(num_robots, dtype=torch.bool, device=device))

    def reset(self, robots: torch.Tensor) -> None:
        """Start again, standing upright and facing forward."""
        state = self.state
        state.quat[robots] = state.quat.new_tensor([1.0, 0.0, 0.0, 0.0])
        state.foot_down[robots] = True
        state.velocity[robots] = 0.0
        state.acceleration[robots] = 0.0
        state.position[robots] = 0.0
        self.since_floor_s[robots] = torch.inf

    def correct_tilt(self, turn: torch.Tensor, robots: torch.Tensor) -> None:
        """Turn the estimate by small angles about the level x and y axes, in rad."""
        angle = turn.norm(dim=-1)
        axis = turn / angle.clamp(min=1e-9)[..., None]
        quat = quat_mul(quat_from_angle_axis(angle, axis), self.state.quat)
        self.state.quat = torch.where(robots[:, None], quat, self.state.quat)
        self.since_floor_s[robots] = 0.0

    def update(self, was_reset: torch.Tensor | None = None) -> BodyState:
        if was_reset is not None and was_reset.any():
            self.reset(was_reset)
        state = self.state
        gyro = self.readings.imu("pelvis", "gyro")
        acc = self.readings.imu("pelvis", "acc")

        # Tilt and heading.
        up = quat_apply_inverse(state.quat, self.up)
        measured_up = acc / acc.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        correction = torch.cross(measured_up, up, dim=-1) / TILT_CORRECTION_TIME_S
        self.since_floor_s = self.since_floor_s + self.step_dt
        correction = correction * (self.since_floor_s > FLOOR_TILT_VALID_S)[:, None]
        turn = (gyro + correction) * self.step_dt
        angle = turn.norm(dim=-1)
        axis = turn / angle.clamp(min=1e-9)[..., None]
        state.quat = quat_mul(state.quat, quat_from_angle_axis(angle, axis))
        state.quat = state.quat / state.quat.norm(dim=-1, keepdim=True)
        up = quat_apply_inverse(state.quat, self.up)

        # Feet.
        angles, speeds = self.readings.joint_angles(), self.readings.joint_speeds()
        torques = self.readings.torque()
        pelvis_velocities = []
        for foot, leg in enumerate(self.legs):
            sole, jacobian, holding = leg.solve(angles, up)
            excess = holding - torques[:, self.motor_columns[foot]]
            # Damped, because a straight leg can carry weight without any torque.
            damped = jacobian @ jacobian.transpose(1, 2)
            damped = damped + 1e-4 * torch.eye(6, device=damped.device)
            force = torch.linalg.solve(damped, jacobian @ excess[..., None])[:, :3, 0]
            state.foot_force[:, foot] = (force * up).sum(dim=-1)
            state.foot_pos[:, foot] = quat_apply(state.quat, sole)
            sole_velocity = (jacobian[:, :3] @ speeds[:, leg.columns, None])[..., 0]
            sole_velocity = sole_velocity + torch.cross(gyro, sole, dim=-1)
            pelvis_velocities.append(quat_apply(state.quat, -sole_velocity))
        from_legs = torch.stack(pelvis_velocities, dim=1)
        feet_speed = (from_legs[:, 0] - from_legs[:, 1]).norm(dim=-1, keepdim=True)
        limit = torch.where(state.foot_down, FOOT_FORCE_OFF_N, FOOT_FORCE_ON_N)
        state.foot_down = state.foot_force > limit + FOOT_FORCE_PER_SPEED * feet_speed

        # Movement: the accelerometer first, then a correction from the legs.
        acceleration = quat_apply(state.quat, acc) - GRAVITY_MPS2 * self.up
        state.acceleration = acceleration
        velocity = state.velocity + acceleration * self.step_dt
        weight = state.foot_force.clamp(min=0.0) * state.foot_down
        total = weight.sum(dim=1, keepdim=True)
        from_legs = (from_legs * weight[..., None]).sum(1) / total.clamp(min=1e-6)
        gain = self.step_dt / (SPEED_CORRECTION_TIME_S + self.step_dt)
        state.velocity = velocity + gain * (from_legs - velocity) * (total > 0.0)
        state.position = state.position + state.velocity * self.step_dt
        return state
