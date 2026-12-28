"""Where the platform will be: G1 works out its rhythm by watching it.

The only thing assumed is that the platform slides back and forth smoothly. How far,
how fast, in which direction and at which moment it turns around are all unknown.

Many possible rhythms are fitted to the tracked positions at the same time. Each one
counts by how well it explains what G1 has seen so far. The forecast is their weighted
average, and its uncertainty is large as long as they still disagree.
"""

import math

import torch

from .body_state import BodyState
from .platform_tracker import PlatformEstimate

# Rhythms that are tried, from one slide to and fro in 1.6 s to one in 16 s.
PERIODS_S = (1.6, 16.0)
NUM_PERIODS = 40
# A new position is used every 0.1 s, as often as the LiDAR finishes a scan.
STEPS_PER_SAMPLE = 5
# Error of a tracked position. Neighbouring ones share part of their error.
POSITION_NOISE_M = 0.05
# Older positions count less, because the robot's own position drifts.
MEMORY_S = 8.0
# Before watching, the platform may slide about this far to each side.
TYPICAL_SLIDE_M = 1.0
TYPICAL_OFFSET_M = 3.0
# The accelerometer's constant error. G1 learns it while it walks on the floor.
TYPICAL_BIAS_MPS2 = 0.5
# While riding: error of the platform's change of speed between two samples.
SPEED_CHANGE_NOISE_MPS = 0.20
# Harder pushes than any platform's come from stumbling.
MAX_PUSH_MPS2 = 8.0
# On the platform, G1's own drift no longer matters, so what it saw stays useful.
RIDING_MEMORY_S = 20.0
# Stepping on or off counts after this many steps, because feet touch briefly.
CHANGE_SURE_STEPS = 15


class PlatformForecast:
    """Learns the rhythm of every robot's platform. Call `update` after every step."""

    def __init__(self, num_robots: int, step_dt: float, device: str):
        self.step_dt, self.device = step_dt, device
        # Double precision, because long sums of similar numbers are compared.
        self.dtype = torch.float64
        low, high = (math.log(period) for period in PERIODS_S)
        periods = torch.linspace(low, high, NUM_PERIODS, device=device).exp()
        self.rates = (2.0 * math.pi / periods).to(self.dtype)
        self.prior = torch.diag(
            torch.tensor(
                [TYPICAL_OFFSET_M, TYPICAL_SLIDE_M, TYPICAL_SLIDE_M, TYPICAL_BIAS_MPS2],
                dtype=self.dtype,
                device=device,
            )
            ** -2
        )

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(num_robots, *shape, dtype=self.dtype, device=device)

        # Running sums of a least-squares fit, for every rhythm and both directions. The
        # four unknowns are the middle of the slide, its sine and cosine part, and the
        # accelerometer's constant error, which only matters while riding.
        self.matrix = zeros(NUM_PERIODS, 4, 4)
        self.vector = zeros(NUM_PERIODS, 4, 2)
        self.square = zeros(1)
        self.origin = zeros(2)
        self.steps = torch.zeros(num_robots, dtype=torch.long, device=device)
        self._solve()

    def reset(self, robots: torch.Tensor) -> None:
        """Forget everything about these robots' platforms."""
        for sums in (self.matrix, self.vector, self.square, self.origin, self.steps):
            sums[robots] = 0

    @property
    def watched_s(self) -> torch.Tensor:
        return self.steps * self.step_dt

    def update(self, position: torch.Tensor, is_seen: torch.Tensor) -> None:
        """Add the platform's present (robots, 2) position over the floor.

        Robots whose platform is not seen start again.
        """
        self.reset(~is_seen)
        position = position.to(self.dtype)
        is_first = (is_seen & (self.steps == 0))[:, None]
        self.origin = torch.where(is_first, position, self.origin)
        is_due = is_seen & (self.steps % STEPS_PER_SAMPLE == 0)
        wave = self._wave(self.watched_s[:, None])[:, 0]
        self._add(wave, position - self.origin, POSITION_NOISE_M, is_due)
        self.steps += is_seen

    def _add(
        self,
        wave: torch.Tensor,
        value: torch.Tensor,
        noise: float,
        robots: torch.Tensor,
        memory_s: float | torch.Tensor = MEMORY_S,
    ) -> None:
        """Add one (robots, 2) measurement, which is `wave` times the unknown fit.

        `memory_s` is how quickly older measurements lose weight.
        """
        if not robots.any():
            return
        span_s = STEPS_PER_SAMPLE * self.step_dt
        keep = torch.as_tensor(-span_s / memory_s, device=self.device).exp()
        keep = keep.expand(len(value))
        certainty = noise**-2
        value = value.to(self.dtype)
        matrix = wave[..., None] * wave[..., None, :] * certainty
        vector = wave[..., None] * value[:, None, None] * certainty
        square = value.square().sum(dim=1, keepdim=True) * certainty
        for name, new in (("matrix", matrix), ("vector", vector), ("square", square)):
            old = getattr(self, name)
            shape = (-1, *[1] * (old.dim() - 1))
            new = keep.view(shape) * old + new
            setattr(self, name, torch.where(robots.view(shape), new, old))
        self._solve()

    def _wave(self, time_s: torch.Tensor) -> torch.Tensor:
        """What the unknowns add to the position: (robots, times, rhythms, 4)."""
        angle = time_s[..., None].to(self.dtype) * self.rates
        one, zero = torch.ones_like(angle), torch.zeros_like(angle)
        return torch.stack([one, angle.sin(), angle.cos(), zero], dim=-1)

    def _wave_rate(self, time_s: torch.Tensor) -> torch.Tensor:
        """How fast `_wave` changes, per second."""
        _, sine, cosine, zero = self._wave(time_s).unbind(dim=-1)
        rate = [zero, self.rates * cosine, -self.rates * sine, zero]
        return torch.stack(rate, dim=-1)

    def _solve(self) -> None:
        """Fit every rhythm, and weigh it by how well it explains the positions."""
        # An invalid number, from a robot that tumbles, must not stop the others.
        broken = ~torch.isfinite(self.vector).all(dim=(1, 2, 3))
        broken |= ~torch.isfinite(self.square).all(dim=1)
        self.reset(broken)
        cholesky = torch.linalg.cholesky(self.matrix + self.prior)
        self.waves = torch.cholesky_solve(self.vector, cholesky)
        self.covariance = torch.cholesky_inverse(cholesky)
        explained = (self.vector * self.waves).sum(dim=(-2, -1))
        size = cholesky.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
        # Both directions are fitted, so the size term counts twice.
        fit = -0.5 * (self.square - explained) - 2.0 * size
        self.weights = torch.softmax(fit, dim=-1)

    def velocity(self) -> torch.Tensor:
        """The platform's present speed over the floor, (robots, 2) in m/s."""
        rate = self._wave_rate(self.watched_s[:, None])[:, 0]
        each = torch.einsum("nkw,nkwd->nkd", rate, self.waves)
        return (self.weights[..., None] * each).sum(dim=1).float()

    def slide(self, ahead_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """How far the platform will have moved after each of the `ahead_s` times.

        Returns (robots, times, 2) in metres, and the uncertainty (robots, times).
        """
        now = self.watched_s[:, None]
        change = self._wave(now + ahead_s) - self._wave(now)
        each = torch.einsum("ntkw,nkwd->ntkd", change, self.waves)
        weights = self.weights[:, None]
        mean = (weights[..., None] * each).sum(dim=2)
        # Uncertainty of each fit, plus how much the rhythms disagree.
        own = torch.einsum("ntkw,nkwv->ntkv", change, self.covariance)
        own = (own * change).sum(dim=-1)
        apart = (each - mean[:, :, None]).square().sum(dim=-1)
        spread = (weights * (own + apart)).sum(dim=2).clamp(min=0.0).sqrt()
        return mean.float(), spread.float()


class RidingForecast(PlatformForecast):
    """Keeps learning the rhythm while G1 stands on the platform.

    From the floor, G1 sees where the platform is. On it, the platform seems to stand
    still. But G1 feels every push: whatever its own legs do not explain is the
    platform speeding up or slowing down.
    """

    def __init__(self, num_robots: int, step_dt: float, device: str):
        super().__init__(num_robots, step_dt, device)
        self.is_riding = torch.zeros(num_robots, dtype=torch.bool, device=device)
        # Steps in a row that disagree with `is_riding`.
        self.changed_steps = torch.zeros(num_robots, device=device)
        # What G1 felt since the last sample, and its own velocity at that time.
        self.felt = torch.zeros(num_robots, 2, device=device)
        self.first_velocity = self.felt.clone()
        self.felt_steps = torch.zeros(num_robots, dtype=torch.long, device=device)

    def follow(
        self,
        state: BodyState,
        platform: PlatformEstimate,
        was_reset: torch.Tensor | None = None,
    ) -> None:
        """Use whatever this step's measurements say about the platform."""
        if was_reset is not None and was_reset.any():
            self._restart(was_reset)
        # A lost platform says nothing about whether G1 still stands on it.
        changed = platform.found & (platform.on_board != self.is_riding)
        self.changed_steps = (self.changed_steps + 1) * changed
        is_sure = self.changed_steps >= CHANGE_SURE_STEPS
        # Back on the floor, its own movement no longer starts from the same place.
        self._restart(is_sure & self.is_riding)
        self.is_riding |= is_sure & platform.on_board
        self.changed_steps[is_sure] = 0.0

        unseen = ~platform.found & ~self.is_riding
        self._restart(unseen)
        is_seen = platform.found & ~self.is_riding & ~platform.on_board
        position = platform.centre + state.position[:, :2]
        is_first = (is_seen & (self.steps == 0))[:, None]
        self.origin = torch.where(is_first, position.to(self.dtype), self.origin)
        has_started = is_seen | (self.steps > 0) | self.is_riding
        is_sample = self.steps % STEPS_PER_SAMPLE == 0
        wave = self._wave(self.watched_s[:, None])[:, 0]
        offset = position.to(self.dtype) - self.origin
        self._add(wave, offset, POSITION_NOISE_M, is_seen & is_sample)
        self._feel(state, platform.on_board)
        self.steps += has_started

    def _feel(self, state: BodyState, on_board: torch.Tensor) -> None:
        """Learn from how the platform pushes G1 along.

        On the floor nothing pushes, so what G1 feels there is the sensor's error.
        """
        is_steady = (self.steps > 0) & (on_board == self.is_riding)
        velocity = state.velocity[:, :2]
        is_start = (self.felt_steps == 0)[:, None]
        self.first_velocity = torch.where(is_start, velocity, self.first_velocity)
        felt = self.felt + state.acceleration[:, :2] * self.step_dt
        self.felt = torch.where(is_start, 0.0, felt)
        is_due = is_steady & (self.felt_steps == STEPS_PER_SAMPLE)
        # What G1 felt, minus what its own legs did, is the platform's.
        change = self.felt - (velocity - self.first_velocity)
        span_s = STEPS_PER_SAMPLE * self.step_dt
        now = self.watched_s[:, None]
        rate = (self._wave_rate(now) - self._wave_rate(now - span_s))[:, 0]
        rate = rate * self.is_riding[:, None, None]
        rate[..., 3] = span_s
        is_usable = is_due & (change.norm(dim=1) < MAX_PUSH_MPS2 * span_s)
        # On the floor, only new positions make older ones fade.
        memory_s = torch.where(self.is_riding, RIDING_MEMORY_S, torch.inf)
        self._add(rate, change, SPEED_CHANGE_NOISE_MPS, is_usable, memory_s)
        # The next stretch starts where this one ends.
        self.first_velocity = torch.where(is_due[:, None], velocity, self.first_velocity)
        self.felt = torch.where(is_due[:, None], 0.0, self.felt)
        self.felt_steps = torch.where(is_due, 1, self.felt_steps + 1) * is_steady

    def _restart(self, robots: torch.Tensor) -> None:
        self.reset(robots)
        self.is_riding[robots] = False
        self.changed_steps[robots] = 0.0
        self.felt_steps[robots] = 0
