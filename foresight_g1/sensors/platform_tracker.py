"""How the G1 finds and follows the platform with its depth camera and LiDAR.

It uses only what the robot has measured and its own estimate of its movement:

1. Every reading is placed where the robot was, and how it was tilted, when that
   reading was taken. The LiDAR's floor points also correct the body's tilt.
2. Points above the floor belong to the platform. Its size is known, so the square
   is moved until platform points lie inside it and floor points outside.
3. A Kalman filter combines these fits and carries the position forward to the
   present. Before boarding, it assumes that the platform keeps its present speed.
   Once a foot is on the platform, the robot's own steps are enough.

Assuming constant speed corrects for the delay, but it does not foresee that the
platform will turn around. `PlatformForecast` does that.
"""

import math
from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import matrix_from_quat, quat_from_angle_axis

from foresight_g1.environments.dynamic_playground.step_up import PLATFORM_HALF_SIZE_M

from .body_state import BodyStateEstimator, Limb
from .g1_sensors import (
    CAMERA_PITCH_RAD,
    CAMERA_POS_M,
    LIDAR_POS_M,
    LIDAR_ROLL_PITCH_RAD,
    depth_points,
    quat_from_roll_pitch,
)
from .readings import SensorReadings

# Beyond this distance the depth noise hides a low platform.
CAMERA_RANGE_M = 2.5
LIDAR_USED_RANGE_M = 5.0
# Leave out the robot's own body.
BODY_RADIUS_M = 0.35
FOOT_RADIUS_M = 0.22

PLATFORM_HEIGHTS_M = (0.05, 0.25)
MIN_PLATFORM_POINTS = 25
MIN_INNER_SHARE = 0.7
# Points this far on the wrong side of the edge are mistakes, not information.
EDGE_BAND_M = 0.25
EDGE_NOISE_M = 0.03
# Neighbouring points share their errors, so a reading counts as this many at most.
MAX_EDGE_POINTS = 100.0
FIT_STEPS = 5
# How uncertain the square is in a direction without a visible edge.
UNSEEN_EDGE_M = 1.0
# Errors that all points of one reading share, for example from a wrong tilt.
READING_NOISE_M = 0.02
# How far a fit may move the square in directions without a visible edge.
FIT_FREEDOM_M = 0.3
# Share of the tilt error that every LiDAR scan removes, 10 times per second.
TILT_GAIN = 0.4
# A fit that disagrees with the filter by more than this many standard deviations
# counts for less.
MAX_SURPRISE = 3.0
# Closer than this, G1 keeps the side of the platform that it is walking to.
CHOOSE_SIDE_BEYOND_M = 1.6
# The platform is lost when this many readings in a row show it somewhere else.
LOST_READINGS = 3
LOST_MARGIN_M = 0.15

# What the filter expects between readings.
PLATFORM_ACCELERATION_MPS2 = 4.0
MAX_PLATFORM_SPEED_MPS = 2.5
OWN_SPEED_NOISE_MPS = 0.2
HEADING_NOISE_RADPS = 0.01

# Steps to look back: the oldest LiDAR point is 9 steps old when a scan arrives.
HISTORY_STEPS = 16


@dataclass
class PlatformEstimate:
    """Where the robot believes the platform is, in the level frame of `BodyState`."""

    found: torch.Tensor
    """(robots,): whether the platform has been seen."""
    centre: torch.Tensor
    """(robots, 2): the platform's centre relative to the pelvis."""
    velocity: torch.Tensor
    """(robots, 2): the platform's speed over the floor. Not updated on board."""
    heading: torch.Tensor
    """(robots,): direction of the platform's sides, in rad."""
    height: torch.Tensor
    """(robots,): the platform's top above the floor."""
    on_board: torch.Tensor
    """(robots,): whether the foot that carries most weight is on the platform."""


class History:
    """The last few values of one quantity, for every robot."""

    def __init__(self, value: torch.Tensor):
        self.values = value[:, None].repeat(1, HISTORY_STEPS, *[1] * (value.dim() - 1))

    def store(self, step: int, value: torch.Tensor) -> None:
        self.values[:, step % HISTORY_STEPS] = value

    def at(self, steps: torch.Tensor) -> torch.Tensor:
        """Values at `steps`, which is (robots,)."""
        robots = torch.arange(len(steps), device=steps.device)
        return self.values[robots, steps % HISTORY_STEPS]


class PlatformTracker:
    """Tracks the platform of every robot. Call `update` after the body state's."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        readings: SensorReadings,
        body: BodyStateEstimator,
    ):
        self.readings, self.body = readings, body
        self.step_dt = env.step_dt
        self.num_robots, self.device = env.num_envs, env.device
        joint_names = list(env.scene["robot"].joint_names)
        self.torso = Limb(env.sim.mj_model, joint_names, "torso_link", env.device)

        def mount(position, roll_pitch) -> tuple[torch.Tensor, torch.Tensor]:
            quat = torch.tensor(quat_from_roll_pitch(*roll_pitch), device=env.device)
            return torch.tensor(position, device=env.device), matrix_from_quat(quat)

        self.mounts = {
            "camera": mount(CAMERA_POS_M, (0.0, CAMERA_PITCH_RAD)),
            "lidar": mount(LIDAR_POS_M, LIDAR_ROLL_PITCH_RAD),
        }

        count, zeros = self.num_robots, self._zeros
        # Platform centre, platform velocity and platform heading.
        self.mean = zeros(count, 5)
        self.covariance = zeros(count, 5, 5)
        # The floor in the level frame: two slopes, and its height below the pelvis.
        self.slope = zeros(count, 2)
        self.floor = zeros(count)
        self.estimate = PlatformEstimate(
            found=torch.zeros(count, dtype=torch.bool, device=env.device),
            centre=zeros(count, 2),
            velocity=zeros(count, 2),
            heading=zeros(count),
            height=zeros(count),
            on_board=torch.zeros(count, dtype=torch.bool, device=env.device),
        )
        self.history = {
            "centre": History(zeros(count, 2)),
            "rise": History(zeros(count)),
            "feet": History(zeros(count, 2, 3)),
            "camera_pos": History(zeros(count, 3)),
            "camera_rot": History(zeros(count, 3, 3)),
            "lidar_pos": History(zeros(count, 3)),
            "lidar_rot": History(zeros(count, 3, 3)),
        }
        self.misses = zeros(count)
        self.last_used = {
            name: torch.full((count,), -1, device=env.device) for name in self.mounts
        }
        self.reset(torch.ones(count, dtype=torch.bool, device=env.device))

    def _zeros(self, *shape: int) -> torch.Tensor:
        return torch.zeros(*shape, device=self.device)

    def reset(self, robots: torch.Tensor) -> None:
        """Forget the platform."""
        self.mean[robots] = 0.0
        self.covariance[robots] = 0.0
        self.slope[robots] = 0.0
        self.floor[robots] = 0.0
        self.misses[robots] = 0.0
        self.estimate.found[robots] = False
        self.estimate.on_board[robots] = False
        self.estimate.height[robots] = 0.0

    def update(self, was_reset: torch.Tensor | None = None) -> PlatformEstimate:
        if was_reset is not None and was_reset.any():
            self.reset(was_reset)
        self._move()
        self._remember()
        self._use_camera()
        self._use_lidar()
        self._drop_failed_fits()
        self._choose_side()

        estimate = self.estimate
        estimate.centre = self.mean[:, :2].clone()
        estimate.velocity = self.mean[:, 2:4].clone()
        estimate.heading = self.mean[:, 4].clone()
        return estimate

    def _choose_side(self) -> None:
        """Before boarding, face the side of the platform that G1 looks at.

        A square looks the same after a quarter turn, so a fit can settle on a
        neighbouring side. G1 would then turn away and step on sideways.
        """
        distance = self.mean[:, :2].norm(dim=1)
        is_far = self.estimate.found & (distance > CHOOSE_SIDE_BEYOND_M)
        towards = torch.atan2(self.mean[:, 1], self.mean[:, 0])
        quarters = ((towards - self.mean[:, 4]) / (0.5 * math.pi)).round()
        self.mean[:, 4] += 0.5 * math.pi * quarters * is_far

    def _drop_failed_fits(self) -> None:
        """Search again wherever a fit gave an invalid number."""
        numbers = [self.mean, self.covariance.flatten(1), self.slope]
        numbers += [self.floor[:, None], self.estimate.height[:, None]]
        failed = ~torch.isfinite(torch.cat(numbers, dim=1)).all(dim=1)
        self.reset(failed)
        past = self.history["centre"]
        past.values = past.values.nan_to_num(0.0, 0.0, 0.0)
        lowest_foot = self.body.state.foot_pos[..., 2].min(dim=1).values
        self.floor = torch.where(failed, lowest_foot, self.floor)

    def centre_at_last_image(self) -> torch.Tensor:
        """Where the platform was when the newest camera image was taken."""
        return self.history["centre"].at(self.last_used["camera"].clamp(min=0))

    # Movement since the last step.

    def _move(self) -> None:
        state, estimate, dt = self.body.state, self.estimate, self.step_dt
        # At the start, the robot stands on the floor.
        lowest_foot = state.foot_pos[..., 2].min(dim=1).values
        is_new = self.floor == 0.0
        self.floor = torch.where(
            is_new, lowest_foot, self.floor - state.velocity[:, 2] * dt
        )

        loaded_foot = state.foot_force.argmax(dim=1)
        robots = torch.arange(self.num_robots, device=self.device)
        foot = state.foot_pos[robots, loaded_foot, :2]
        inside = self._to_platform(foot[:, None] - self.mean[:, None, :2])[:, 0]
        is_inside = (inside.abs() < PLATFORM_HALF_SIZE_M).all(dim=-1)
        foot_height = state.foot_pos[robots, loaded_foot, 2] - self.floor
        is_raised = foot_height > 0.5 * estimate.height
        # In the air, keep the previous answer.
        in_air = ~state.foot_down.any(dim=1)
        on_board = estimate.found & is_inside & is_raised
        estimate.on_board = torch.where(in_air, estimate.on_board, on_board)

        # The robot's own speed is relative to what it stands on.
        carried = estimate.on_board[:, None]
        self.mean[:, :2] += (
            self.mean[:, 2:4] * ~carried - state.velocity[:, :2]
        ) * dt
        transition = torch.eye(5, device=self.device).repeat(self.num_robots, 1, 1)
        transition[:, 0, 2] = transition[:, 1, 3] = dt * ~estimate.on_board
        noise = torch.tensor(
            [(OWN_SPEED_NOISE_MPS * dt) ** 2] * 2
            + [(PLATFORM_ACCELERATION_MPS2 * dt) ** 2 * 5.0] * 2
            + [(HEADING_NOISE_RADPS * dt) ** 2 * 5.0],
            device=self.device,
        )
        self.covariance = transition @ self.covariance @ transition.transpose(1, 2)
        self.covariance = self.covariance + torch.diag(noise)
        # On board, the platform's position says nothing about its speed.
        free = (~estimate.on_board)[:, None, None]
        self.covariance[:, 2:4, [0, 1, 4]] *= free
        self.covariance[:, [0, 1, 4], 2:4] *= free
        # Without readings the speed is unknown, but it stays within reason.
        for index in (2, 3):
            self.covariance[:, index, index].clamp_(max=4.0)

    def _remember(self) -> None:
        step, state, history = self.readings.step, self.body.state, self.history
        to_level = matrix_from_quat(state.quat)
        position, rotation = self.torso.poses(self.readings.joint_angles())[:2]
        for name, (mount_pos, mount_rot) in self.mounts.items():
            in_pelvis = position + rotation @ mount_pos
            history[f"{name}_pos"].store(
                step, (to_level @ in_pelvis[..., None])[..., 0]
            )
            history[f"{name}_rot"].store(step, to_level @ rotation @ mount_rot)
        history["centre"].store(step, self.mean[:, :2])
        history["rise"].store(step, state.position[:, 2])
        history["feet"].store(step, state.foot_pos)

    # Readings.

    def _new_reading(self, name: str, age_s: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return when each robot's newest reading was taken, and if it is new."""
        has_reading = torch.isfinite(age_s)
        age = torch.where(has_reading, age_s, torch.zeros_like(age_s))
        taken = self.readings.step - (age / self.step_dt).round().long()
        is_new = has_reading & (taken != self.last_used[name])
        self.last_used[name] = torch.where(is_new, taken, self.last_used[name])
        return taken, is_new

    def _place(self, name: str, points: torch.Tensor, taken: torch.Tensor):
        """Turn points into the level frame, relative to where the pelvis was."""
        position = self.history[f"{name}_pos"].at(taken)
        rotation = self.history[f"{name}_rot"].at(taken)
        return points @ rotation.transpose(1, 2) + position[:, None]

    def _is_body(self, points: torch.Tensor, taken: torch.Tensor) -> torch.Tensor:
        feet = self.history["feet"].at(taken)[..., :2]
        near_foot = (torch.cdist(points[..., :2], feet) < FOOT_RADIUS_M).any(dim=-1)
        return near_foot | (points[..., :2].norm(dim=-1) < BODY_RADIUS_M)

    def _straighten(self, points: torch.Tensor) -> torch.Tensor:
        """Correct the tilt with the floor's slope, for small angles."""
        slope = self.slope[:, None]
        level = points.clone()
        level[..., :2] += slope * points[..., 2:]
        level[..., 2] -= (slope * points[..., :2]).sum(dim=-1)
        return level

    def _use_camera(self) -> None:
        reading = self.readings.depth
        if reading.value is None:
            return
        taken, is_new = self._new_reading("camera", reading.age_s)
        if not is_new.any():
            return
        in_camera = depth_points(reading.value)
        points = self._place("camera", in_camera, taken)
        usable = (in_camera[..., 0] > 0) & (in_camera[..., 0] < CAMERA_RANGE_M)
        usable &= ~self._is_body(points, taken)
        # Without a LiDAR scan yet, the floor's slope is unknown.
        usable &= (self.last_used["lidar"] >= 0)[:, None]
        points = self._straighten(points)
        centre = self.history["centre"].at(taken)[:, None]
        self._fit(points, centre, usable, taken, is_new)

    def _use_lidar(self) -> None:
        reading = self.readings.lidar
        taken, is_new = self._new_reading("lidar", reading.age_s)
        if not is_new.any():
            return
        steps_back = (self.readings.lidar_point_age_s() / self.step_dt).round().long()
        parts = []
        newest_rise = self.history["rise"].at(taken)
        for back in steps_back.unique().tolist():
            # Points of one scan were measured at different moments.
            index = (steps_back == back).nonzero()[:, 0]
            values = reading.value[:, index]
            moment = taken - back
            points = self._place("lidar", values[..., :3], moment)
            usable = (values[..., 3] > 0) & ~self._is_body(points, moment)
            usable &= points[..., :2].norm(dim=-1) < LIDAR_USED_RANGE_M
            # Give all points the pelvis height of the newest ones.
            points[..., 2] += (self.history["rise"].at(moment) - newest_rise)[:, None]
            centre = self.history["centre"].at(moment)[:, None]
            centre = centre.expand(-1, len(index), 2)
            parts.append((points, centre, usable))
        points, centre, usable = (torch.cat(values, dim=1) for values in zip(*parts))
        has_floor = self._fit_floor(points, usable, taken, is_new)
        self._fit(self._straighten(points), centre, usable, taken, is_new)
        self._correct_tilt(has_floor)

    def _fit_floor(self, points, usable, taken, is_new) -> torch.Tensor:
        """Fit a plane to the floor, ignoring whatever stands on it.

        Returns which robots saw enough of the floor.
        """
        risen = self.body.state.position[:, 2] - self.history["rise"].at(taken)
        design = torch.cat([points[..., :2], torch.ones_like(points[..., :1])], dim=-1)
        plane = torch.cat([self.slope, (self.floor + risen)[:, None]], dim=-1)
        prior = torch.diag(plane.new_tensor([1.0, 1.0, 1e-3]))
        for scale in (0.15, 0.10, 0.06, 0.04, 0.03, 0.03):
            error = points[..., 2] - (design @ plane[..., None])[..., 0]
            weight = usable / (1.0 + (error / scale) ** 2) ** 2
            weighted = design * weight[..., None]
            matrix = weighted.transpose(1, 2) @ design + prior
            change = weighted.transpose(1, 2) @ error[..., None]
            plane = plane + torch.linalg.solve(matrix, change)[..., 0]
        enough = is_new & (usable.sum(dim=1) > 100)
        enough &= torch.isfinite(plane).all(dim=1)
        self.slope = torch.where(enough[:, None], plane[:, :2], self.slope)
        self.floor = torch.where(enough, plane[:, 2] - risen, self.floor)
        return enough

    def _correct_tilt(self, robots: torch.Tensor) -> None:
        """Pass part of the floor's slope on to the body's tilt."""
        part = TILT_GAIN * self.slope * robots[:, None]
        turn = torch.stack([-part[:, 1], part[:, 0], self._zeros(len(part))], dim=-1)
        self.body.correct_tilt(turn, robots)
        self.slope = self.slope - part
        # Turn the remembered poses too, so late readings do not count it twice.
        angle = turn.norm(dim=-1)
        axis = turn / angle.clamp(min=1e-9)[:, None]
        rotation = matrix_from_quat(quat_from_angle_axis(angle, axis))[:, None]
        for name in self.mounts:
            past = self.history[f"{name}_rot"]
            past.values = rotation @ past.values
            past = self.history[f"{name}_pos"]
            past.values = (rotation @ past.values[..., None])[..., 0]
        past = self.history["feet"]
        past.values = (rotation[:, None] @ past.values[..., None])[..., 0]

    # Fitting the square.

    def _to_platform(self, points: torch.Tensor, heading=None) -> torch.Tensor:
        """Turn (robots, points, 2) into directions along the platform's sides."""
        heading = self.mean[:, 4] if heading is None else heading
        cosine, sine = heading.cos()[:, None], heading.sin()[:, None]
        x, y = points[..., 0], points[..., 1]
        return torch.stack([cosine * x + sine * y, cosine * y - sine * x], dim=-1)

    def _edge_terms(self, offsets, is_top, is_floor, change, heading, band):
        """Return the cost, matrix and vector of a least-squares step.

        `offsets` are points relative to the expected centre. `change` moves the
        square by (x, y) and turns it.
        """
        local = self._to_platform(offsets - change[:, None, :2], heading + change[:, 2])
        size, axis = local.abs().max(dim=-1)
        outside = size - PLATFORM_HALF_SIZE_M
        side = local.gather(-1, axis[..., None])[..., 0].sign()
        angle = (heading + change[:, 2])[:, None]
        along = torch.stack([angle.cos(), angle.sin()], dim=-1)
        across = torch.stack([-angle.sin(), angle.cos()], dim=-1)
        normal = torch.where((axis == 0)[..., None], along, across) * side[..., None]
        other = local.gather(-1, 1 - axis[..., None])[..., 0]
        turning = torch.where(axis == 0, other, -other) * side
        slope = torch.cat([-normal, turning[..., None]], dim=-1)

        error = torch.where(is_top, outside.clamp(min=0.0), outside.clamp(max=0.0))
        used = (is_top | is_floor) & (outside.abs() < band)
        wrong = used & (error != 0.0)
        edge = used & (outside.abs() < 1.5 * EDGE_NOISE_M)
        cost = (error.square().clamp(max=band**2) * (is_top | is_floor)).sum(dim=1)

        def matrix(mask: torch.Tensor) -> torch.Tensor:
            weight = (MAX_EDGE_POINTS / mask.sum(dim=1).clamp(min=1)).clamp(max=1.0)
            weighted = slope * (mask * weight[:, None])[..., None]
            return weighted.transpose(1, 2) @ slope / EDGE_NOISE_M**2

        weight = (MAX_EDGE_POINTS / wrong.sum(dim=1).clamp(min=1)).clamp(max=1.0)
        weighted = slope * (wrong * weight[:, None])[..., None]
        vector = (weighted.transpose(1, 2) @ error[..., None])[..., 0]
        return cost, matrix(wrong), vector / EDGE_NOISE_M**2, matrix(edge)

    def _fit(self, points, centre, usable, taken, is_new) -> None:
        """Move the square to fit the points, and update the filter."""
        risen = self.body.state.position[:, 2] - self.history["rise"].at(taken)
        height = points[..., 2] - (self.floor + risen)[:, None]
        found = self.estimate.found
        is_raised = (height > PLATFORM_HEIGHTS_M[0]) & (height < PLATFORM_HEIGHTS_M[1])
        is_raised &= usable
        self._find(points[..., :2], height, is_raised, usable, taken, is_new & ~found)

        # Leave out points halfway up, which could be either.
        middle = 0.5 * self.estimate.height[:, None]
        clear = 0.3 * middle
        is_top = usable & (height > middle + clear) & (height < PLATFORM_HEIGHTS_M[1])
        is_floor = usable & (height < middle - clear)

        offsets = points[..., :2] - centre
        self._notice_loss(points, offsets, is_top, is_new & found)
        robots = is_new & found & self.estimate.found
        measured = [0, 1, 4]
        identity = torch.eye(3, device=self.device)
        hold = identity / FIT_FREEDOM_M**2
        change = self._zeros(self.num_robots, 3)
        heading = self.mean[:, 4]
        for _ in range(FIT_STEPS):
            _, matrix, vector, edge = self._edge_terms(
                offsets, is_top, is_floor, change, heading, EDGE_BAND_M
            )
            vector = vector + change @ hold
            change = change - torch.linalg.solve(matrix + hold, vector)

        # Uncertainty of this fit. Directions without a visible edge stay unknown.
        # The last term must outweigh rounding errors, or this can turn negative.
        spread = torch.linalg.inv(edge + identity / UNSEEN_EDGE_M**2)
        spread = spread + READING_NOISE_M**2 * identity
        expected = self.covariance[:, measured][:, :, measured] + spread
        certainty = torch.linalg.inv(expected)
        surprise = (change[:, None] @ certainty @ change[..., None])[:, 0, 0]
        surprise = surprise.clamp(min=0.0).sqrt()
        trust = (MAX_SURPRISE / surprise.clamp(min=1e-6)).clamp(max=1.0)
        cross = self.covariance[:, :, measured]
        gain = cross @ certainty
        covariance = self.covariance - gain @ cross.transpose(1, 2)
        covariance = 0.5 * (covariance + covariance.transpose(1, 2))
        self.covariance = torch.where(
            robots[:, None, None], covariance, self.covariance
        )
        full_change = (gain @ change[..., None])[..., 0] * trust[:, None]
        self._shift(full_change * robots[:, None], taken)

        # The platform's height, from points well inside it.
        local = self._to_platform(offsets - change[:, None, :2])
        inner = is_top & (local.abs() < 0.6).all(dim=-1)
        count = inner.sum(dim=1)
        average = (height * inner).sum(dim=1) / count.clamp(min=1)
        better = robots & (count > MIN_PLATFORM_POINTS)
        self.estimate.height += 0.1 * (average - self.estimate.height) * better

    def _notice_loss(self, points, offsets, is_top, robots) -> None:
        """Start searching again if the platform points are not where expected."""
        near = is_top & (points[..., :2].norm(dim=-1) < CAMERA_RANGE_M)
        limit = PLATFORM_HALF_SIZE_M + LOST_MARGIN_M
        inside = near & (self._to_platform(offsets).abs() < limit).all(dim=-1)
        count = near.sum(dim=1)
        enough = robots & (count > MIN_PLATFORM_POINTS)
        missed = inside.sum(dim=1) < 0.3 * count
        self.misses = torch.where(enough, (self.misses + 1) * missed, self.misses)
        is_lost = self.misses >= LOST_READINGS
        self.misses[is_lost] = 0.0
        self.estimate.found = self.estimate.found & ~is_lost

    def _shift(self, change: torch.Tensor, taken: torch.Tensor) -> None:
        """Correct the filter, and the remembered positions along with it."""
        steps = torch.arange(HISTORY_STEPS, device=self.device)
        now = self.readings.step
        # The step that each place in the history holds.
        held = now - (now - steps) % HISTORY_STEPS
        since = (held - taken[:, None]).clamp(min=0) * self.step_dt
        drift = change[:, None, 2:4] * since[..., None]
        drift = drift * ~self.estimate.on_board[:, None, None]
        self.history["centre"].values += change[:, None, :2] + drift
        delay = (now - taken)[:, None] * self.step_dt
        self.mean = self.mean + change
        speed = self.mean[:, 2:4].norm(dim=-1, keepdim=True)
        self.mean[:, 2:4] *= (MAX_PLATFORM_SPEED_MPS / speed.clamp(min=1e-6)).clamp(
            max=1.0
        )
        self.mean[:, :2] += change[:, 2:4] * delay * ~self.estimate.on_board[:, None]

    def _find(self, points, height, is_raised, usable, taken, robots) -> None:
        """Look for a platform that is not known yet."""
        count = is_raised.sum(dim=1)
        robots = robots & (count >= MIN_PLATFORM_POINTS)
        if not robots.any():
            return
        weight = is_raised.float()
        middle = (points * weight[..., None]).sum(1) / count.clamp(min=1)[:, None]
        for radius in (1.5, 1.2):
            near = (points - middle[:, None]).norm(dim=-1) < radius
            weight = (is_raised & near).float()
            total = weight.sum(dim=1).clamp(min=1.0)
            middle = (points * weight[..., None]).sum(dim=1) / total[:, None]
        is_top = is_raised
        is_floor = usable & (height < 0.03)

        best_cost = torch.full((self.num_robots,), math.inf, device=self.device)
        best = self._zeros(self.num_robots, 3)
        damping = 10.0 * torch.eye(3, device=self.device)
        offsets = points - middle[:, None]
        # A square looks the same after a quarter turn.
        for angle in torch.linspace(-math.pi / 4, math.pi / 4, 7).tolist()[:-1]:
            heading = torch.full((self.num_robots,), angle, device=self.device)
            change = self._zeros(self.num_robots, 3)
            for _ in range(10):
                _, matrix, vector, _ = self._edge_terms(
                    offsets, is_top, is_floor, change, heading, 0.5
                )
                change = change - torch.linalg.solve(matrix + damping, vector)
            cost = self._edge_terms(offsets, is_top, is_floor, change, heading, 0.5)[0]
            is_better = cost < best_cost
            best_cost = torch.where(is_better, cost, best_cost)
            change = change + torch.stack([0 * heading, 0 * heading, heading], dim=-1)
            best = torch.where(is_better[:, None], change, best)

        # A real platform has no floor points inside it. Noise on bare floor does.
        local = self._to_platform(offsets - best[:, None, :2], best[:, 2])
        inner = usable & (local.abs() < 0.8 * PLATFORM_HALF_SIZE_M).all(dim=-1)
        inner_top = (inner & is_raised).sum(dim=1)
        robots = robots & (inner_top > MIN_INNER_SHARE * inner.sum(dim=1))

        centre = middle + best[:, :2]
        moved = self.mean[:, :2] - self.history["centre"].at(taken)
        turn = math.pi / 2
        heading = torch.remainder(best[:, 2] + turn / 2, turn) - turn / 2
        mean = torch.cat(
            [centre + moved, self._zeros(self.num_robots, 2), heading[:, None]], dim=-1
        )
        start = torch.diag(mean.new_tensor([0.1**2] * 2 + [1.0] * 2 + [0.1**2]))
        self.history["centre"].values += torch.where(
            robots[:, None], mean[:, :2] - self.mean[:, :2], 0.0
        )[:, None]
        self.mean = torch.where(robots[:, None], mean, self.mean)
        self.covariance = torch.where(robots[:, None, None], start, self.covariance)
        average = (height * weight).sum(dim=1) / weight.sum(dim=1).clamp(min=1.0)
        self.estimate.height = torch.where(robots, average, self.estimate.height)
        self.estimate.found = self.estimate.found | robots
