"""Where the platform will be: G1 works out its rhythm by watching it.

The only thing assumed is that the platform slides back and forth smoothly. How far,
how fast, in which direction and at which moment it turns around are all unknown.

Many possible rhythms are fitted to the tracked positions at the same time. Each one
counts by how well it explains what G1 has seen so far. The forecast is their weighted
average, and its uncertainty is large as long as they still disagree.
"""

import math

import torch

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
                [TYPICAL_OFFSET_M, TYPICAL_SLIDE_M, TYPICAL_SLIDE_M],
                dtype=self.dtype,
                device=device,
            )
            ** -2
        )

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(num_robots, *shape, dtype=self.dtype, device=device)

        # Running sums of a least-squares fit, for every rhythm and both directions.
        self.matrix = zeros(NUM_PERIODS, 3, 3)
        self.vector = zeros(NUM_PERIODS, 3, 2)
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
        if is_due.any():
            offset = position - self.origin
            wave = self._wave(self.watched_s[:, None])[:, 0]
            keep = math.exp(-STEPS_PER_SAMPLE * self.step_dt / MEMORY_S)
            certainty = POSITION_NOISE_M**-2
            matrix = wave[..., None] * wave[..., None, :] * certainty
            vector = wave[..., None] * offset[:, None, None] * certainty
            square = offset.square().sum(dim=1, keepdim=True) * certainty
            for name, new in (
                ("matrix", matrix),
                ("vector", vector),
                ("square", square),
            ):
                old = getattr(self, name)
                due = is_due.view(-1, *[1] * (old.dim() - 1))
                setattr(self, name, torch.where(due, keep * old + new, old))
            self._solve()
        self.steps += is_seen

    def _wave(self, time_s: torch.Tensor) -> torch.Tensor:
        """(robots, times) to (robots, times, rhythms, 3): one, sine and cosine."""
        angle = time_s[..., None].to(self.dtype) * self.rates
        return torch.stack([torch.ones_like(angle), angle.sin(), angle.cos()], dim=-1)

    def _solve(self) -> None:
        """Fit every rhythm, and weigh it by how well it explains the positions."""
        cholesky = torch.linalg.cholesky(self.matrix + self.prior)
        self.waves = torch.cholesky_solve(self.vector, cholesky)
        self.covariance = torch.cholesky_inverse(cholesky)
        explained = (self.vector * self.waves).sum(dim=(-2, -1))
        size = cholesky.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
        # Both directions are fitted, so the size term counts twice.
        fit = -0.5 * (self.square - explained) - 2.0 * size
        self.weights = torch.softmax(fit, dim=-1)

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
