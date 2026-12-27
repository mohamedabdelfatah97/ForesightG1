"""When and where G1 steps onto the platform, once it can look ahead.

A reactive G1 walks towards where the platform is now. Here it picks the moment to
step over instead, and walks to where the platform's edge will be at that moment. It
prefers moments when the platform hardly moves, which is around its turning points.

From the first step onto the platform, both versions steer the same way.
"""

from collections.abc import Callable

import torch

from foresight_g1.environments.dynamic_playground.commands import StopPointCommandCfg
from foresight_g1.environments.dynamic_playground.step_up import PLATFORM_HALF_SIZE_M

from .body_state import BodyState
from .platform_forecast import PlatformForecast
from .platform_tracker import PlatformEstimate

# What G1 can aim with.
REACTIVE = "reactive"
CONSTANT_SPEED = "constant speed"
RHYTHM = "predictive"
EXACT_FUTURE = "exact future"
AIMS = (REACTIVE, CONSTANT_SPEED, RHYTHM, EXACT_FUTURE)

# G1 steps over from here: distance from the pelvis to the platform's edge.
STANDOFF_M = 0.30
# From there, both feet land on the platform between these times.
STEP_OVER_S = (0.3, 0.7)
# G1 needs this long to start walking.
START_WALKING_S = 0.3
# It waits further back and walks the last bit, because steps from a standstill take
# an unpredictable time.
RUN_UP_S = 1.0
RUN_UP_SPEED_MPS = 0.4
# How strongly G1 corrects its position, and when it is close enough to wait.
FOLLOW_GAIN = 2.0
ARRIVED_M = 0.08
LEAVE_AGAIN_M = 0.15
# Walking sideways is slower than walking ahead.
SIDEWAYS_EFFORT = 1.5
# The platform is wide enough to step on this far beside its middle.
BESIDE_MIDDLE_M = 0.20
# How far ahead moments are compared, and how finely.
HORIZON_S = 6.0
INTERVAL_S = 0.1
# G1 waits this much longer to have the platform slide 1 m less while it steps over.
SECONDS_PER_METRE = 8.0
# Keep the chosen moment unless another one is this much better.
CHANGE_PLAN_S = 0.4
# Watch the platform until its position this far ahead is known this well.
WATCH_AHEAD_S = 3.0
WATCH_UNCERTAINTY_M = 0.20
MAX_WATCH_S = 5.0
# Close enough to the planned place to step over: ahead and sideways.
AT_EDGE_M = (0.12, 0.20)
# G1 plans again if it is this far from the place while still beside the platform.
MISSED_EDGE_M = 0.60
# Leaving the platform changes what the robot's own movement is measured against.
ON_BOARD_STEPS = 10


def turned(points: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Turn (robots, ..., 2) by one angle per robot."""
    angle = angle.view(-1, *[1] * (points.dim() - 2))
    x, y = points.unbind(dim=-1)
    cosine, sine = angle.cos(), angle.sin()
    return torch.stack([cosine * x - sine * y, sine * x + cosine * y], dim=-1)


class BoardingPlanner:
    """Steers every robot to the platform's future edge, until it steps over."""

    def __init__(
        self,
        aim: str,
        steering: StopPointCommandCfg,
        num_robots: int,
        step_dt: float,
        device: str,
        true_slide: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ):
        """`true_slide` is only for the exact future: how far the platform really
        moves within the given times, (robots, times, 2) in the level frame."""
        if aim not in AIMS[1:]:
            raise ValueError(f"no plan needed for: {aim}")
        if aim == EXACT_FUTURE and true_slide is None:
            raise ValueError("the exact future needs `true_slide`")
        self.aim, self.steering, self.step_dt = aim, steering, step_dt
        self.true_slide = true_slide
        self.forecast = PlatformForecast(num_robots, step_dt, device)
        count = round((HORIZON_S + STEP_OVER_S[1]) / INTERVAL_S)
        self.times = INTERVAL_S * torch.arange(1, count + 1, device=device)
        self.num_moments = round(HORIZON_S / INTERVAL_S)
        self.steps_over = [round(time / INTERVAL_S) for time in STEP_OVER_S]

        def flags() -> torch.Tensor:
            return torch.zeros(num_robots, dtype=torch.bool, device=device)

        self.landing = torch.zeros(num_robots, 2, device=device)
        """Where the platform's centre should be when the feet land. Also relative to
        the pelvis now, but in the level frame. Only used for drawing."""

        self.is_ready, self.is_walking, self.is_boarding = flags(), flags(), flags()
        self.on_board_steps = torch.zeros(num_robots, device=device)
        self.has_plan = flags()
        self.moment_s = torch.full((num_robots,), torch.inf, device=device)
        """Time left until the chosen moment."""
        self.spot = torch.zeros(num_robots, 2, device=device)
        """Where the pelvis should be at that moment, relative to the pelvis now and
        along the platform's sides."""

    def reset(self, robots: torch.Tensor) -> None:
        for flag in (self.is_ready, self.is_walking, self.is_boarding):
            flag[robots] = False
        self.on_board_steps[robots] = 0.0
        self.moment_s[robots] = torch.inf
        self.forecast.reset(robots)

    def update(
        self,
        command: torch.Tensor,
        state: BodyState,
        heading: torch.Tensor,
        platform: PlatformEstimate,
        was_reset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Replace the reactive (vx, vy, yaw rate) command until G1 steps over."""
        if was_reset is not None and was_reset.any():
            self.reset(was_reset)
        found, on_board = platform.found, platform.on_board
        self.on_board_steps = (self.on_board_steps + 1) * on_board
        is_riding = self.on_board_steps >= ON_BOARD_STEPS
        self.reset(~found)
        # Having ridden the platform, G1 would have to watch it again.
        self.is_ready &= ~is_riding
        self.forecast.update(
            platform.centre + state.position[:, :2], found & ~is_riding
        )

        slide, spread = self._look_ahead(platform)
        # Plan along the platform's sides: x goes ahead and y to the left.
        edge = turned(platform.centre, -platform.heading)
        edge = edge - edge.new_tensor([PLATFORM_HALF_SIZE_M + STANDOFF_M, 0.0])
        self._choose(edge, turned(slide, -platform.heading), spread, platform.heading)

        # Step over at the chosen moment, or when a foot is already on the platform.
        is_near = (self.spot.abs() < self.spot.new_tensor(AT_EDGE_M)).all(dim=1)
        is_time = self.is_ready & (self.moment_s <= self.step_dt) & is_near
        self.is_boarding |= is_time | on_board
        # Plan again if the platform slid away before G1 got on.
        missed = ~on_board & (edge.norm(dim=1) > MISSED_EDGE_M) & self._is_outside(platform)
        self.is_boarding &= ~missed

        planned = self._walk(command, heading, platform)
        return torch.where((self.is_boarding | ~found)[:, None], command, planned)

    def _is_outside(self, platform: PlatformEstimate) -> torch.Tensor:
        """Whether the pelvis is not above the platform."""
        local = turned(platform.centre, -platform.heading)
        return (local.abs() > PLATFORM_HALF_SIZE_M).any(dim=1)

    def _look_ahead(self, platform) -> tuple[torch.Tensor, torch.Tensor]:
        """How far the platform will have moved after every one of `times`."""
        if self.aim == RHYTHM:
            slide, spread = self.forecast.slide(self.times)
            at = round(WATCH_AHEAD_S / INTERVAL_S) - 1
            is_sure = spread[:, at] < WATCH_UNCERTAINTY_M
            is_late = self.forecast.watched_s > MAX_WATCH_S
            self.is_ready |= platform.found & (is_sure | is_late)
            return slide, spread
        self.is_ready = platform.found.clone()
        if self.aim == EXACT_FUTURE:
            slide = self.true_slide(self.times)
        else:
            slide = platform.velocity[:, None] * self.times[:, None]
        return slide, torch.zeros_like(slide[..., 0])

    def _choose(self, edge, slide, spread, heading) -> None:
        """Pick the moment to step over."""
        # How far the platform travels while G1 steps over.
        travelled = slide.diff(dim=1).norm(dim=-1).cumsum(dim=1)
        travelled = torch.nn.functional.pad(travelled, (1, 0))
        count, (first, second) = self.num_moments, self.steps_over
        travel = travelled[:, second : second + count]
        travel = travel - travelled[:, first : first + count]
        times, spread = self.times[:count], spread[:, :count]

        # The platform keeps moving until the feet land, so line up with that place.
        landing = (first + second) // 2
        spots = edge[:, None] + slide[:, landing : landing + count]
        landings = spots + spots.new_tensor([PLATFORM_HALF_SIZE_M + STANDOFF_M, 0.0])
        aside = spots[..., 1]
        aside = aside.sign() * (aside.abs() - BESIDE_MIDDLE_M).clamp(min=0.0)
        spots = torch.stack([spots[..., 0], aside], dim=-1)
        # Either G1 can still get to the start of the run-up, or it is on its way.
        waiting = self._at_run_up(spots, times)
        effort = waiting * waiting.new_tensor([1.0, SIDEWAYS_EFFORT])
        needed = effort.norm(dim=-1) / RUN_UP_SPEED_MPS + RUN_UP_S + START_WALKING_S
        is_on_its_way = (waiting.abs() < waiting.new_tensor(AT_EDGE_M)).all(dim=-1)
        is_reachable = (needed <= times) | is_on_its_way
        cost = times + SECONDS_PER_METRE * (travel + spread)
        self.moment_s = self.moment_s - self.step_dt
        is_kept = (times - self.moment_s[:, None]).abs() <= INTERVAL_S
        cost = cost - CHANGE_PLAN_S * is_kept
        cost = torch.where(is_reachable, cost, torch.inf)
        best, index = cost.min(dim=1)

        # Count a kept moment down exactly. Its place is still updated.
        robots = torch.arange(len(edge), device=edge.device)
        keep = is_kept[robots, index]
        moment = torch.where(keep, self.moment_s, times[index])
        has_plan = torch.isfinite(best)
        # Without a reachable moment, go where the platform is now.
        self.moment_s = torch.where(has_plan, moment, torch.inf)
        self.spot = torch.where(has_plan[:, None], spots[robots, index], edge)
        self.landing = turned(landings[robots, index], heading)
        self.has_plan = has_plan

    def _at_run_up(self, spot: torch.Tensor, left_s: torch.Tensor) -> torch.Tensor:
        """Where the pelvis should be now, to be at `spot` when the time is over."""
        back = RUN_UP_SPEED_MPS * left_s.clamp(0.0, RUN_UP_S)
        return torch.stack([spot[..., 0] - back, spot[..., 1]], dim=-1)

    def _walk(self, command, heading, platform) -> torch.Tensor:
        """Wait at the start of the run-up, then arrive at the chosen moment."""
        cfg = self.steering
        target = self._at_run_up(self.spot, self.moment_s)
        is_running_up = self.moment_s < RUN_UP_S + START_WALKING_S
        velocity = FOLLOW_GAIN * target
        velocity[:, 0] += RUN_UP_SPEED_MPS * is_running_up
        # Without a plan, walk to the edge as it is now.
        velocity = torch.where(self.has_plan[:, None], velocity, self.spot)
        speed = velocity.norm(dim=1)
        limit = torch.where(self.is_walking, ARRIVED_M, LEAVE_AGAIN_M)
        is_off = target.norm(dim=1) > limit
        self.is_walking = self.is_ready & (is_off | is_running_up | ~self.has_plan)
        direction = velocity / speed.clamp(min=1e-6)[:, None]
        speed = speed.clamp(cfg.min_speed_mps, cfg.max_speed_mps) * self.is_walking
        direction = turned(direction, platform.heading - heading)

        # Turn towards the platform, also while waiting.
        error = torch.remainder(platform.heading - heading + torch.pi, 2 * torch.pi)
        error = error - torch.pi
        turn = (cfg.yaw_gain * error).clamp(
            -cfg.max_yaw_rate_radps, cfg.max_yaw_rate_radps
        )
        on_the_spot = turn.sign() * turn.abs().clamp(min=cfg.min_turn_rate_radps)
        on_the_spot = on_the_spot * (error.abs() > cfg.resume_yaw_rad)
        turn = torch.where(self.is_walking, turn, on_the_spot)
        return torch.cat([direction * speed[:, None], turn[:, None]], dim=1)
