"""The Unitree G1's real sensors, mounted where the real robot has them.

Positions and tilts come from Unitree's own robot model, g1_29dof_rev_1_0.urdf in
https://github.com/unitreerobotics/unitree_ros, relative to `torso_link`.
Ranges and viewing angles come from the RealSense D435i and Livox Mid-360 specs.

Already in the simulated robot: pelvis IMU, and joint angles, speeds and torques.
Added here: torso, camera and LiDAR IMUs, colour camera, depth camera and LiDAR.
Not simulated: microphones, temperatures, voltages, battery and hand sensors.
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.sensor import (
    BuiltinSensorCfg,
    CameraSensorCfg,
    ObjRef,
    RayCastSensorCfg,
)

# RealSense D435i, tilted about 48 degrees down.
CAMERA_POS_M = (0.0576235, 0.01753, 0.42987)
CAMERA_PITCH_RAD = 0.8307767239493009
DEPTH_VIEW_DEG = (87.0, 58.0)
COLOUR_VIEW_DEG = (69.4, 42.5)
DEPTH_RANGE_M = (0.2, 10.0)
# Stereo depth error grows with distance squared: 2 cm at 2 m. The camera's
# spec allows up to 2%, which is 4 cm at 2 m.
DEPTH_NOISE_PER_M = 0.005

# Livox Mid-360, mounted upside down so that it looks mostly at the floor.
LIDAR_POS_M = (0.0002835, 0.00003, 0.428434)
LIDAR_ROLL_PITCH_RAD = (math.pi, 0.05112069379091391)
LIDAR_ELEVATION_DEG = (-7.0, 52.0)
LIDAR_RANGE_M = (0.1, 40.0)
LIDAR_NOISE_M = 0.02
LIDAR_POINTS_PER_SCAN = 20_000

# The robot's head shell encloses the camera and the LiDAR, but the real one has
# openings for them. This geom group is drawn in the viewer, not seen by sensors.
HEAD_GEOM_GROUP = 1
VISIBLE_GEOM_GROUPS = (0, 2)

IMU_SITES = {
    "torso": "imu_in_torso",
    "camera": "d435i",
    "lidar": "mid360",
}


def quat_from_roll_pitch(roll: float, pitch: float) -> tuple[float, ...]:
    """Quaternion (w, x, y, z) of a URDF roll and pitch, without yaw."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    return (cp * cr, cp * sr, sp * cr, -sp * sr)


def camera_quat() -> tuple[float, ...]:
    """Turn the camera link (x forward) into a MuJoCo camera (-z forward)."""
    link = np.array(quat_from_roll_pitch(0.0, CAMERA_PITCH_RAD))
    link_to_view = np.array([0.5, 0.5, -0.5, -0.5])
    result = np.zeros(4)
    mujoco.mju_mulQuat(result, link, link_to_view)
    return tuple(result.tolist())


@dataclass
class Mid360PatternCfg:
    """Points spread evenly over the LiDAR's view.

    The real LiDAR never repeats its pattern. This one is the same in every scan.
    """

    num_points: int = LIDAR_POINTS_PER_SCAN

    def generate_rays(
        self, mj_model: mujoco.MjModel | None, device: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del mj_model
        index = torch.arange(self.num_points, device=device, dtype=torch.float64)
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        azimuth = (index * golden_angle) % (2.0 * math.pi)
        low, high = (math.sin(math.radians(deg)) for deg in LIDAR_ELEVATION_DEG)
        z = low + (high - low) * (index + 0.5) / self.num_points
        flat = torch.sqrt(1.0 - z**2)
        directions = torch.stack(
            [flat * torch.cos(azimuth), flat * torch.sin(azimuth), z], dim=1
        ).float()
        return torch.zeros_like(directions), directions


def add_g1_sensors(
    cfg: ManagerBasedRlEnvCfg,
    depth_height_px: int = 62,
    colour_height_px: int = 62,
    lidar_points: int = LIDAR_POINTS_PER_SCAN,
) -> None:
    """Add the missing sensors to an environment. The policy's inputs stay the same.

    A camera height or point count of 0 leaves that sensor out.
    """
    robot = cfg.scene.entities["robot"]
    robot_spec = robot.spec_fn

    def spec_with_mounts() -> mujoco.MjSpec:
        spec = robot_spec()
        torso = spec.body("torso_link")
        torso.add_site(
            name=IMU_SITES["camera"],
            pos=CAMERA_POS_M,
            quat=quat_from_roll_pitch(0.0, CAMERA_PITCH_RAD),
            group=5,
        )
        torso.add_site(
            name=IMU_SITES["lidar"],
            pos=LIDAR_POS_M,
            quat=quat_from_roll_pitch(*LIDAR_ROLL_PITCH_RAD),
            group=5,
        )
        for geom in torso.geoms:
            if geom.meshname == "head_link":
                geom.group = HEAD_GEOM_GROUP
        return spec

    robot.spec_fn = spec_with_mounts

    imus = [
        BuiltinSensorCfg(
            name=f"{name}_imu_{kind}",
            sensor_type=sensor_type,
            obj=ObjRef(type="site", name=site, entity="robot"),
        )
        for name, site in IMU_SITES.items()
        for kind, sensor_type in (("gyro", "gyro"), ("acc", "accelerometer"))
    ]
    cameras = [
        CameraSensorCfg(
            name=name,
            parent_body="robot/torso_link",
            pos=CAMERA_POS_M,
            quat=camera_quat(),
            fovy=view_deg[1],
            width=image_width(height, view_deg),
            height=height,
            data_types=(data_type,),
            enabled_geom_groups=VISIBLE_GEOM_GROUPS,
        )
        for name, view_deg, height, data_type in (
            ("depth_camera", DEPTH_VIEW_DEG, depth_height_px, "depth"),
            ("colour_camera", COLOUR_VIEW_DEG, colour_height_px, "rgb"),
        )
        if height > 0
    ]
    lidar = RayCastSensorCfg(
        name="lidar",
        frame=ObjRef(type="site", name=IMU_SITES["lidar"], entity="robot"),
        pattern=Mid360PatternCfg(num_points=lidar_points),
        max_distance=LIDAR_RANGE_M[1],
        # The robot's own body can block the view, as on the real robot.
        exclude_parent_body=False,
        include_geom_groups=VISIBLE_GEOM_GROUPS,
    )
    lidars = [lidar] if lidar_points > 0 else []
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (*imus, *cameras, *lidars)


def image_width(height_px: int, view_deg: tuple[float, float]) -> int:
    """Width that gives square pixels for a (horizontal, vertical) view."""
    horizontal, vertical = (math.tan(math.radians(deg) / 2) for deg in view_deg)
    return round(height_px * horizontal / vertical)


def pixel_slopes(
    rows: int, columns: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """How far right and down each depth pixel looks, per metre forward."""
    slope_x, slope_y = (math.tan(math.radians(deg) / 2) for deg in DEPTH_VIEW_DEG)
    x = ((torch.arange(columns, device=device) + 0.5) / columns * 2 - 1) * slope_x
    y = ((torch.arange(rows, device=device) + 0.5) / rows * 2 - 1) * slope_y
    return x.expand(rows, columns), y[:, None].expand(rows, columns)


def depth_image(env: ManagerBasedRlEnv, noise: bool = True) -> torch.Tensor:
    """Depth in metres as (robots, rows, columns), like the D435i reports it.

    It is measured along the camera's axis, and 0 means no measurement.
    """
    # The simulator gives the length of each pixel's ray, and 0 for no hit.
    ray_length = env.scene["depth_camera"].data.depth[..., 0]
    rows, columns = ray_length.shape[1:]
    x, y = pixel_slopes(rows, columns, ray_length.device)
    depth = ray_length / torch.sqrt(1.0 + x**2 + y**2)
    in_range = (depth >= DEPTH_RANGE_M[0]) & (depth <= DEPTH_RANGE_M[1])
    if noise:
        depth = depth + torch.randn_like(depth) * DEPTH_NOISE_PER_M * depth**2
    return depth * in_range


def lidar_points(
    env: ManagerBasedRlEnv, noise: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """LiDAR points in the LiDAR's own frame, and which of them are valid.

    Shapes are (robots, points, 3) and (robots, points).
    """
    sensor = env.scene["lidar"]
    distance = sensor.data.distances
    is_valid = (distance >= LIDAR_RANGE_M[0]) & (distance <= LIDAR_RANGE_M[1])
    if noise:
        distance = distance + torch.randn_like(distance) * LIDAR_NOISE_M
    _, directions = sensor.cfg.pattern.generate_rays(None, str(distance.device))
    return directions * (distance * is_valid)[..., None], is_valid


def depth_points(depth: torch.Tensor) -> torch.Tensor:
    """Turn depth images into points in the camera's frame: x forward, z up.

    The shape is (robots, rows * columns, 3). Pixels without a measurement give
    the camera's own position.
    """
    x, y = pixel_slopes(*depth.shape[1:], depth.device)
    return torch.stack([depth, -x * depth, -y * depth], dim=-1).flatten(1, 2)
