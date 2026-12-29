import math

import numpy as np

from scipy.special import log_ndtr, ndtr

from .base import BasePolicy, ParameterGroup, ParameterSpec
from .beta_schedule import NoBeta

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_SQRT_2PI = math.sqrt(2.0 * math.pi)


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
            lp0, lp1 = (
                (lp_stay, lp_switch) if self.current == 0 else (lp_switch, lp_stay)
            )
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


# Gauss-Legendre nodes on [0, 1] for the race integral
_GL_N = 48
_GL_X, _GL_W = np.polynomial.legendre.leggauss(_GL_N)
_GL_X = 0.5 * (_GL_X + 1.0)
_GL_W = 0.5 * _GL_W
_LBA_CHUNK = (
    16384  # trials per block in the vectorised likelihood (48 nodes -> ~0.8M floats)
)


def _lba_rate_pdf(x, v, A):
    """Density of an LBA accumulator's finishing rate D = d / (1 - a), d ~ N(v, 1),
    a ~ U[0, A], threshold 1 (finishing time T = 1 / D), at x > 0."""
    z1, z0 = x - v, x * (1.0 - A) - v
    # Phi(z1) - Phi(z0) from the upper tails when both are near 1 (no cancellation)
    dphi = np.where(z0 > 0, ndtr(-z0) - ndtr(-z1), ndtr(z1) - ndtr(z0))
    f1, f0 = np.exp(-0.5 * z1 * z1), np.exp(-0.5 * z0 * z0)
    out = (v * dphi - (f1 - f0) / _SQRT_2PI) / (A * x * x)
    return np.maximum(out, 0.0)


def _lba_rate_cdf(x, v, A):
    """P(D <= x) for the accumulator above, x > 0 (includes d <= 0, D = 'never')."""
    z1, z0 = x - v, x * (1.0 - A) - v
    g1 = z1 * ndtr(z1) + np.exp(-0.5 * z1 * z1) / _SQRT_2PI
    g0 = z0 * ndtr(z0) + np.exp(-0.5 * z0 * z0) / _SQRT_2PI
    return np.clip((g1 - g0) / (A * x), 0.0, 1.0)


def _lba_win(v, v_other, A):
    """P(the accumulator with mean drift 'v' finishes, and first), per trial."""
    s = 1.0 / (1.0 - A)
    lo = np.maximum(np.minimum(v, v * s) - 7.0 * s, 1e-6)
    hi = np.maximum(np.maximum(v, v * s) + 7.0 * s, lo + 1e-6)
    width = (hi - lo)[:, None]
    x = lo[:, None] + width * _GL_X[None, :]
    return (
        _lba_rate_pdf(x, v[:, None], A) * _lba_rate_cdf(x, v_other[:, None], A) * width
    ) @ _GL_W


def lba_choice_logp(v0, v1, A):
    """Log P(port 0) and log P(port 1) of a 2-accumulator linear ballistic race
    (Brown & Heathcote 2008) with mean drifts 'v0', 'v1' (arrays), drift SD 1,
    start points U[0, A], threshold 1, conditioned on at least one accumulator
    finishing. Vectorised over trials.

    Only the slower accumulator's win probability is integrated (so the rarer
    choice is computed directly, not as a small difference); the faster one's
    is 1 - P(neither finishes) - that, with P(neither) = Phi(-v0) Phi(-v1)."""
    v0 = np.atleast_1d(np.asarray(v0, float))
    v1 = np.atleast_1d(np.asarray(v1, float))
    lp0 = np.empty(v0.shape)
    lp1 = np.empty(v0.shape)
    for i in range(0, len(v0), _LBA_CHUNK):
        a, b = v0[i : i + _LBA_CHUNK], v1[i : i + _LBA_CHUNK]
        slow0 = a <= b
        lo_v, hi_v = np.where(slow0, a, b), np.where(slow0, b, a)
        w_slow = _lba_win(lo_v, hi_v, A)
        finish = 1.0 - ndtr(-a) * ndtr(-b)
        p_slow = np.clip(w_slow / finish, 1e-9, 0.5)
        p0 = np.where(slow0, p_slow, 1.0 - p_slow)
        lp0[i : i + _LBA_CHUNK] = np.log(p0)
        lp1[i : i + _LBA_CHUNK] = np.log1p(-p0)
    return lp0, lp1


class RaceLBA(BasePolicy):
    """
    Q-learning read out by a linear ballistic accumulator race (RL-LBA; Brown &
    Heathcote 2008; McDougle & Collins 2021; Miletic et al. 2021) instead of a
    softmax.

    Values, choice trace and their updates are exactly those of 'Qlearn' (the
    6-parameter Qlearn): Q[choice] += alpha_c * pe, Q[other] += alpha_u * pe
    (clipped to [0, 1]), h += alpha_h * (choice - h); Q = [0.5, 0.5], h = 0.5 at
    each reset.

    Each trial one accumulator per port races to a threshold of 1. Its drift is
    drawn from N(v_port, 1) and its start point from U[0, A]:

        v_0 = v0 + w * (Q[0] + bias) - sticky * (h - 0.5)
        v_1 = v0 + w * (Q[1] - bias) + sticky * (h - 0.5)

    The first to finish is chosen (conditioned on at least one finishing). The
    threshold and drift SD are fixed at 1 because, without response times, the
    choice probabilities are unchanged when distances or speeds are rescaled.
    Unlike a softmax, the choice depends on the overall drift level 'v0' and on
    the start-point range 'A', not only on the value difference: with both
    drifts low, either accumulator may fail to finish and choices become more
    random.

    'logits()' returns log-probabilities (so this policy uses 'NoBeta'). The
    likelihood is computed for all trials at once by 'batch_logp()', which
    'DecisionModel' uses when a policy provides it; Q and h do not depend on
    the model's choice probabilities, so the race integrals can be vectorised.
    """

    default_beta_schedule = NoBeta

    class Params(ParameterGroup):
        alpha_c = ParameterSpec(
            "alpha_c", (0.0, 0.99), description="Learning rate for chosen option"
        )
        alpha_u = ParameterSpec(
            "alpha_u", (-0.99, 0.99), description="Learning rate for unchosen option"
        )
        bias = ParameterSpec(
            "bias", (-1.0, 1.0), default=0.0, description="Bias toward port 0 vs port 1"
        )
        alpha_h = ParameterSpec(
            "alpha_h",
            (0.0, 1.0),
            default=0.0,
            description="Learning rate of the choice trace",
        )
        sticky = ParameterSpec(
            "sticky",
            (0.0, 20.0),
            default=0.0,
            description="Perseverance added to the drift",
        )
        w = ParameterSpec(
            "w", (0.0, 20.0), default=5.0, description="Drift per unit of value"
        )
        v0 = ParameterSpec(
            "v0", (-5.0, 10.0), default=1.0, description="Drift common to both ports"
        )
        A = ParameterSpec(
            "A",
            (0.01, 0.9),
            default=0.5,
            description="Start-point range (threshold = 1)",
        )

    params: Params

    def reset(self):
        self.q = [0.5, 0.5]
        self.h = 0.5

    def forget(self):
        pass

    def _drifts(self, q0, q1, h):
        p = self.params
        st = p["sticky"] * (h - 0.5)
        return (
            p["v0"] + p["w"] * (q0 + p["bias"]) - st,
            p["v0"] + p["w"] * (q1 - p["bias"]) + st,
        )

    def logits(self):
        d0, d1 = self._drifts(self.q[0], self.q[1], self.h)
        lp0, lp1 = lba_choice_logp(d0, d1, self.params["A"])
        return (float(lp0[0]), float(lp1[0]))

    def update(self, choice, reward):
        p = self.params
        other = 1 - choice
        pe = reward - self.q[choice]
        self.q[choice] = min(max(self.q[choice] + p["alpha_c"] * pe, 0.0), 1.0)
        self.q[other] = min(max(self.q[other] + p["alpha_u"] * pe, 0.0), 1.0)
        self.h += p["alpha_h"] * (choice - self.h)

    def batch_logp(self, choices, rewards, resets):
        """Log-probability of each observed choice (0/1), all trials at once."""
        n = len(choices)
        q0s, q1s, hs = np.empty(n), np.empty(n), np.empty(n)
        self.reset()
        for t, (c, r, rs) in enumerate(zip(choices, rewards, resets)):
            if rs:
                self.reset()
            q0s[t], q1s[t], hs[t] = self.q[0], self.q[1], self.h
            self.update(c, r)
        d0, d1 = self._drifts(q0s, q1s, hs)
        lp0, lp1 = lba_choice_logp(d0, d1, self.params["A"])
        return np.where(np.asarray(choices) == 0, lp0, lp1)

    def get_state(self):
        return dict(q0=self.q[0], q1=self.q[1], h=self.h)
