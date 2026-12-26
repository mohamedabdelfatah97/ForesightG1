"""What the G1's sensors would really report: late, noisy and incomplete.

The simulator measures everything at every policy step. `SensorReadings` turns
that into what a program on the real robot would receive at that moment:

- Cameras: 30 images per second, each arriving 40 to 80 ms after it was taken.
- LiDAR: 10 scans per second. A scan is collected while the robot moves, so its
  oldest points are 80 ms older than its newest.
- Missing depth pixels and LiDAR points.
- IMUs: noise and a constant offset per robot.
- Motor torque: an estimate that is off by a constant factor per joint.
- Joint encoders: noise, plus the constant offset per joint from Unitree's training.

Where the numbers come from:

- Camera delay: 2 to 4 policy steps, https://arxiv.org/abs/2602.06382 (used on a G1)
- Missing pixels, 5%: https://arxiv.org/abs/2602.03002 (used on a G1)
- Missing LiDAR points, 10%: https://arxiv.org/abs/2603.16328 (used on a G1)
- IMU noise and offsets: data sheets of the BMI055 (camera) and ICM-40609-D
  (LiDAR). Unitree does not publish them for the pelvis and torso IMUs, so those
  use the BMI055's.
- A robot measures its gyro offset while it stands still at power-up. That 90% of
  it is removed this way is our own assumption, and so are the LiDAR delay, the
  torque error and the encoder noise.

The policy's present inputs keep the noise that Unitree's training gives them.
"""

import math
from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv

from .g1_sensors import depth_image, lidar_points

CAMERA_RATE_HZ = 30.0
CAMERA_DELAY_STEPS = (2, 4)
MISSING_PIXELS = 0.05

LIDAR_RATE_HZ = 10.0
LIDAR_DELAY_STEPS = (1, 3)
MISSING_POINTS = 0.10

# (offset limit, noise) in rad/s and m/s2, with the noise over a 100 Hz bandwidth.
BMI055 = {"gyro": (0.0175, 0.0024), "acc": (0.59, 0.015)}
ICM40609 = {"gyro": (0.0175, 0.0008), "acc": (0.39, 0.010)}
IMUS = {
    "pelvis": BMI055,
    "torso": BMI055,
    "camera": BMI055,
    "lidar": ICM40609,
}

GYRO_OFFSET_LEFT = 0.1

JOINT_ANGLE_NOISE_RAD = 0.002
JOINT_SPEED_NOISE_RADPS = 0.1

TORQUE_SCALE_ERROR = 0.10
TORQUE_NOISE_NM = 0.5


@dataclass
class Reading:
    """The newest measurement that has arrived, and when it was taken."""

    value: torch.Tensor
    age_s: torch.Tensor
    """Seconds since the measurement, per robot. Infinite before the first one."""


class DelayedStream:
    """Hands out measurements only after they have had time to arrive."""

    def __init__(self, num_robots: int, delay_steps: tuple[int, int], device: str):
        low, high = delay_steps
        self.delay = torch.randint(low, high + 1, (num_robots,), device=device)
        self.max_delay = high
        self.sent: list[tuple[int, torch.Tensor]] = []
        self.value: torch.Tensor | None = None
        self.taken_at = torch.full((num_robots,), -math.inf, device=device)
        self.valid_from = torch.zeros(num_robots, dtype=torch.long, device=device)

    def send(self, step: int, value: torch.Tensor) -> None:
        self.sent.append((step, value.clone()))
        if self.value is None:
            self.value = torch.zeros_like(value)

    def receive(self, step: int) -> None:
        for taken_at, value in self.sent:
            arrives_now = (taken_at + self.delay == step) & (
                taken_at >= self.valid_from
            )
            self.value[arrives_now] = value[arrives_now]
            self.taken_at[arrives_now] = float(taken_at)
        self.sent = [item for item in self.sent if item[0] + self.max_delay > step]

    def forget(self, robots: torch.Tensor, step: int) -> None:
        """Drop everything measured before a robot was put back at the start."""
        if self.value is not None:
            self.value[robots] = 0
        self.taken_at[robots] = -math.inf
        self.valid_from[robots] = step


class SensorReadings:
    """The realistic readings of all robots. Call `update` after every step."""

    def __init__(self, env: ManagerBasedRlEnv):
        self.env = env
        self.step = -1
        num_robots, device = env.num_envs, env.device
        self._cameras = {
            name: DelayedStream(num_robots, CAMERA_DELAY_STEPS, device)
            for name in ("depth_camera", "colour_camera")
        }
        # Both images come from one device, so they arrive together.
        self._cameras["colour_camera"].delay = self._cameras["depth_camera"].delay
        self._lidar = DelayedStream(num_robots, LIDAR_DELAY_STEPS, device)
        self._steps_per_scan = round(1.0 / (LIDAR_RATE_HZ * env.step_dt))
        self._scan: torch.Tensor | None = None

        def offset(limit: float, size: int) -> torch.Tensor:
            return (2 * torch.rand(num_robots, size, device=device) - 1) * limit

        self._imu_offsets = {
            (name, kind): offset(limit, 3)
            for name, model in IMUS.items()
            for kind, (limit, _) in model.items()
        }
        for (_, kind), imu_offset in self._imu_offsets.items():
            if kind == "gyro":
                imu_offset *= GYRO_OFFSET_LEFT
        num_motors = env.scene["robot"].data.actuator_force.shape[1]
        self._torque_scale = 1.0 + offset(TORQUE_SCALE_ERROR, num_motors)

    def update(self, was_reset: torch.Tensor | None = None) -> None:
        """Take this step's measurements. `was_reset` marks robots that restarted."""
        self.step += 1
        scene = self.env.scene
        streams = (*self._cameras.values(), self._lidar)

        if was_reset is not None and was_reset.any() and self._scan is not None:
            self._scan[was_reset] = 0
            for stream in streams:
                stream.forget(was_reset, self.step)

        if self._is_camera_step():
            depth = depth_image(self.env)
            is_missing = torch.rand_like(depth) < MISSING_PIXELS
            self._cameras["depth_camera"].send(self.step, depth * ~is_missing)
            self._cameras["colour_camera"].send(
                self.step, scene["colour_camera"].data.rgb
            )

        # Each step adds its share of the points, so a scan is spread over time.
        points, is_valid = lidar_points(self.env)
        is_valid = is_valid & (torch.rand_like(points[..., 0]) >= MISSING_POINTS)
        measured = torch.cat([points * is_valid[..., None], is_valid[..., None]], -1)
        part = self.step % self._steps_per_scan
        if self._scan is None:
            self._scan = torch.zeros_like(measured)
        self._scan[:, part :: self._steps_per_scan] = measured[
            :, part :: self._steps_per_scan
        ]

        if part == self._steps_per_scan - 1:
            self._lidar.send(self.step, self._scan)
        for stream in streams:
            stream.receive(self.step)

    def _is_camera_step(self) -> bool:
        """True when a new image is due. At 50 steps/s that is 3 of every 5."""
        images_per_step = CAMERA_RATE_HZ * self.env.step_dt
        due = math.floor((self.step + 1) * images_per_step + 1e-6)
        return self.step == 0 or due > math.floor(self.step * images_per_step + 1e-6)

    def _read(self, stream: DelayedStream) -> Reading:
        return Reading(
            stream.value, (self.step - stream.taken_at) * self.env.step_dt
        )

    @property
    def depth(self) -> Reading:
        """(robots, rows, columns) in metres. 0 means no measurement."""
        return self._read(self._cameras["depth_camera"])

    @property
    def colour(self) -> Reading:
        """(robots, rows, columns, 3), from 0 to 255."""
        return self._read(self._cameras["colour_camera"])

    @property
    def lidar(self) -> Reading:
        """(robots, points, 4): x, y, z in the LiDAR's frame and 1 if valid.

        The age is that of the newest points. Point i was measured
        `lidar_point_age_s()[i]` earlier than that.
        """
        if self._lidar.value is None:
            self._lidar.value = torch.zeros_like(self._scan)
        return self._read(self._lidar)

    def lidar_point_age_s(self) -> torch.Tensor:
        parts = torch.arange(self._scan.shape[1], device=self._scan.device)
        last = self._steps_per_scan - 1
        return (last - parts % self._steps_per_scan) * self.env.step_dt

    def imu(self, name: str, kind: str) -> torch.Tensor:
        """Turning rate ("gyro") or acceleration ("acc") of one IMU, (robots, 3)."""
        if name == "pelvis":
            sensor = {"gyro": "imu_ang_vel", "acc": "imu_lin_acc"}[kind]
        else:
            sensor = f"{name}_imu_{kind}"
        true_value = self.env.scene[f"robot/{sensor}"].data
        _, noise = IMUS[name][kind]
        return (
            true_value
            + self._imu_offsets[name, kind]
            + torch.randn_like(true_value) * noise
        )

    def torque(self) -> torch.Tensor:
        """Estimated motor torque in Nm, (robots, motors)."""
        true_value = self.env.scene["robot"].data.actuator_force
        noise = torch.randn_like(true_value) * TORQUE_NOISE_NM
        return true_value * self._torque_scale + noise

    def joint_angles(self) -> torch.Tensor:
        """Joint angles in rad, (robots, joints)."""
        true_value = self.env.scene["robot"].data.joint_pos_biased
        return true_value + torch.randn_like(true_value) * JOINT_ANGLE_NOISE_RAD

    def joint_speeds(self) -> torch.Tensor:
        """Joint speeds in rad/s, (robots, joints)."""
        true_value = self.env.scene["robot"].data.joint_vel
        return true_value + torch.randn_like(true_value) * JOINT_SPEED_NOISE_RADPS
