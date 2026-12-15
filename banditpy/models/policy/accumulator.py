import math

from scipy.special import log_ndtr, ndtr

from .base import BasePolicy, ParameterGroup, ParameterSpec
from .beta_schedule import NoBeta

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


class DiffusionSwitch(BasePolicy):
    """
    Stay/switch as a drift-diffusion process across trials: a decision variable x
    accumulates evidence that the current port is worse, with diffusion noise
    inside the accumulator, and the animal switches when x crosses a bound.

    After each outcome on the current port (one trial = one time step):

        x <- lam * x + w_miss * (1 - reward) - w_rew * reward + noise,   noise ~ N(0, 1)

    The animal switches on the next trial if x >= theta (the bound); a switch
    resets x to 'x0' on the new port. The noise standard deviation is fixed at 1,
    so 'w_miss', 'w_rew', 'x0' and 'theta' are in noise units.

    x is never observed, so the likelihood tracks a belief about it, a Gaussian
    N(m, v) (assumed-density filter):

        P(switch) = P(x >= theta) = 1 - Phi((theta - m) / sqrt(v))
        stay:   condition on x < theta (moments of the truncated Gaussian)
        switch: m = x0, v = 0
        then the outcome:  m <- lam * m + drift(reward),  v <- lam^2 * v + 1

    Because the noise accumulates, each stay is evidence that x was still below
    the bound and pulls the belief down: switching falls the longer a run lasts
    for the same outcomes. With readout noise only (P(switch) = sigmoid(x - theta),
    x deterministic) the model would equal 'MVTForager' with a fixed environment
    rate (alpha_rho = 0): a leaky linear accumulator with a reset on switching.

    'lam' is the retention (1 = perfect integration, 0 = only the last outcome).
    The first choice of a session is 50/50 (or set by the optional 'bias'
    toward port 0). 'logits()' returns log-probabilities, so this policy uses
    'NoBeta'.
    """

    default_beta_schedule = NoBeta

    class Params(ParameterGroup):
        w_miss = ParameterSpec(
            "w_miss",
            (0.0, 10.0),
            description="Evidence for leaving added by a miss (noise units)",
        )
        w_rew = ParameterSpec(
            "w_rew",
            (0.0, 10.0),
            description="Evidence for leaving removed by a reward (noise units)",
        )
        lam = ParameterSpec(
            "lam",
            (0.0, 1.0),
            description="Retention of x per trial (1 = perfect integration)",
        )
        theta = ParameterSpec(
            "theta",
            (0.0, 20.0),
            description="Bound: switch when x reaches it (noise units)",
        )
        x0 = ParameterSpec(
            "x0",
            (-10.0, 10.0),
            default=0.0,
            active=False,
            description="Start of x on a newly chosen port",
        )
        bias = ParameterSpec(
            "bias",
            (-1.0, 1.0),
            default=0.0,
            active=False,
            description="Bias toward port 0 vs port 1 (adds +-2*bias to the port-0 logit)",
        )

    params: Params

    def reset(self):
        self.current = None  # port chosen on the last trial
        self.m = 0.0  # belief about x: mean
        self.v = 0.0  # belief about x: variance

    def forget(self):
        pass

    def _z(self):
        """Standardised distance to the bound, (theta - m) / sqrt(v)."""
        s = math.sqrt(max(self.v, 1e-12))
        return (self.params["theta"] - self.m) / s

    def logits(self):
        side = 2.0 * self.params["bias"]  # toward port 0
        if self.current is None:
            lp0 = -math.log1p(math.exp(-side))
            lp1 = -math.log1p(math.exp(side))
        else:
            z = self._z()
            lp_stay = float(log_ndtr(z))  # log P(x < theta)
            lp_switch = float(log_ndtr(-z))  # log P(x >= theta)
            lp0, lp1 = (lp_stay, lp_switch) if self.current == 0 else (lp_switch, lp_stay)
            if side:  # side bias on top of the stay/switch rule
                lo = lp0 - lp1 + side
                lp0 = -math.log1p(math.exp(-lo)) if lo > -700 else lo
                lp1 = -math.log1p(math.exp(lo)) if lo < 700 else -lo
        # keep both away from 0 / -inf, as the other NoBeta policies do
        lp0 = min(max(lp0, math.log(1e-9)), math.log1p(-1e-9))
        lp1 = min(max(lp1, math.log(1e-9)), math.log1p(-1e-9))
        return (lp0, lp1)

    def _condition_stay(self):
        """Moments of N(m, v) truncated to x < theta."""
        if self.v <= 0.0:
            return
        s = math.sqrt(self.v)
        z = (self.params["theta"] - self.m) / s
        # inverse Mills ratio phi(z) / Phi(z), computed in logs for z << 0
        log_phi = -0.5 * z * z - _LOG_SQRT_2PI
        r = math.exp(log_phi - float(log_ndtr(z)))
        self.m -= s * r
        self.v *= max(1.0 - z * r - r * r, 1e-9)

    def update(self, choice, reward):
        p = self.params
        if self.current is None or choice != self.current:
            self.m, self.v = p["x0"], 0.0  # new port: x starts at x0
        else:
            self._condition_stay()
        drift = p["w_miss"] * (1.0 - reward) - p["w_rew"] * reward
        lam = p["lam"]
        self.m = lam * self.m + drift
        self.v = lam * lam * self.v + 1.0
        self.current = choice

    def get_state(self):
        """Belief about x after the last outcome and P(switch) on the next trial."""
        if self.current is None:
            return None
        return dict(m=self.m, v=self.v, p_switch=float(ndtr(-self._z())))
