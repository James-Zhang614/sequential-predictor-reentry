"""Sequential evidence for a candidate correction to a forecast.  Needs only numpy.

The candidate forecast is  baseline + w * q.  Every month, record
    e     realised baseline error, y - baseline
    q     the correction that was proposed before the month (0 if none)
    s2    a variance estimate for the error that was known before the month

EvidenceGate   claims about every month so far.  gate.lower > 0 rejects "the correction was never useful"; gate.upper <= w / 2 rejects
               "exposure w has helped in every active month so far".
AverageGain    claims about the average over the record.  avg.gain(w) bounds the average change in squared error from exposure w.
Monitor        the complete rule with its states: watching, exposed, stopped; openings expire unless new evidence renews them.
design_check   what can be known before any outcome: the size of the correction and the time a decision will take.
pool_month     one month of several series as a single portfolio (e, q, s2).

None of these says anything about future months without an assumption about persistence.
Run  python evidence_gate.py ledger.csv  on a file with columns e,q,s2 (and optionally month).
"""
from __future__ import annotations
import math
import sys
import numpy as np

BETS = (0.125, 0.25, 0.5, 1.0)


# ---------------------------------------------------------------- before any outcome
def information_needed(alpha=0.05, power=0.80):
    """(expected information that any design needs, information that a design with a fixed total needs), for a margin of one"""
    a, b = power, alpha
    any_design = 2 * (a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b)))
    return any_design, (_z(1 - alpha) + _z(power)) ** 2


def horizon(r2, availability=1.0, timing=1.0, alpha=0.05, power=0.80):
    """months before "some positive weight helps" can be certified, if a share r2 of the baseline's mean squared error is predictable
    in active months: (lower bound for every design, requirement for a design with a fixed total of information)"""
    rate = availability * timing * r2 / (1 - r2)
    return tuple(k / rate for k in information_needed(alpha, power))


def design_check(q, s2, credible_r2=0.01, alpha=0.05, power=0.80):
    """Uses only past corrections and variance estimates. s2 stands in for the innovation variance and past averages for expectations,
    so the horizons are planning values, not bounds."""
    q, s2 = np.asarray(q, float), np.asarray(s2, float)
    on = q != 0
    if not on.any():
        raise ValueError("the correction was never active")
    p, ratio = float(on.mean()), float(np.mean(q[on] ** 2) / np.mean(s2[on]))
    rate = float(np.sum(q[on] ** 2 / s2[on]) / len(q))
    any_design, fixed = information_needed(alpha, power)
    return dict(availability=p, correction_to_error_ratio=ratio, timing_factor=rate / (p * ratio), information_per_month=rate,
                weight_cap=min(1.0, math.sqrt(credible_r2 / ratio)), months_full_exposure_if_perfect=(4 * any_design / rate, 4 * fixed / rate),
                months_some_weight=horizon(credible_r2, p, rate / (p * ratio), alpha, power))


# ---------------------------------------------------------------- several series
def pool_month(e, q, s2, past, weights="simple"):
    """One month of M series as a portfolio (e, q, s2).  past: at least 120 months x M of returns before this month.
    weights: "simple" (q / s2), "raw" (q / M: the portfolio whose alignment decides about the average squared error) or "efficient".
    The variance is the largest of the 12- and 120-month variance of today's portfolio and the value implied by shrunk correlations."""
    e, q, s2 = (np.asarray(x, float) for x in (e, q, s2))
    if not q.any():
        return 0.0, 0.0, 1.0
    past = np.asarray(past, float)[-120:]
    C = shrunk_correlations(past)
    a = q / s2 if weights == "simple" else q / len(q) if weights == "raw" else _efficient(q, s2, past)
    r, d = past @ a, a * np.sqrt(s2)
    return float(a @ e), float(a @ q), float(max(r.var(), r[-12:].var(), d @ C @ d))


def shrunk_correlations(past):
    """correlations shrunk towards zero as in Ledoit and Wolf (2004)"""
    x = (past - past.mean(0)) / past.std(0)
    n, p = x.shape
    C = x.T @ x / n
    if p > 1:
        spread = ((C - np.eye(p)) ** 2).sum()
        noise = ((x ** 2).T @ (x ** 2) / n - C ** 2).sum() / n
        k = min(1.0, noise / spread) if spread > 0 else 1.0
        C = (1 - k) * C + k * np.eye(p)
    return C


def _efficient(q, s2, past):
    """weights a with a_m q_m >= 0 that maximise (a'q)^2 / a'Va, by coordinate descent"""
    on = q != 0
    sign, size = np.sign(q[on]), np.abs(q[on])
    d = np.sqrt(s2[on]) * sign
    G = shrunk_correlations(past[:, on]) * np.outer(d, d)
    b = np.zeros(on.sum())
    for _ in range(100000):
        old = b.copy()
        for j in range(len(b)):
            b[j] = max(0.0, b[j] + (size[j] - G[j] @ b) / G[j, j])
        if np.abs(b - old).max() <= 1e-13 * max(1e-300, np.abs(b).max()):
            break
    a = np.zeros(len(q))
    a[on] = b * sign
    return a


# ---------------------------------------------------------------- claims about every month so far
def _factors(z, iota, bets, c, damped):
    """logarithms of the two one-step factors for the standardised evidence z (any shape); the last axis runs over the bets"""
    g = bets / (c + bets ** 2 * iota) if damped else bets
    u = np.asarray(z)[..., None] * g
    symmetric = math.log(2.0) - np.logaddexp(0.0, -2.0 * u)
    variance = _logK(u) - np.log1p(0.5 * c * g ** 2 * iota)
    return symmetric, variance


def _logK(u):
    v = np.maximum(u, -1.0)
    return np.where(u >= -1.0, np.log1p(v + 0.5 * v * v), -math.log(2.0))


def _logmeanexp(a):
    m = a.max(axis=-1)
    return m + np.log(np.exp(a - m[..., None]).mean(axis=-1))


class EvidenceGate:
    """Symmetric and variance ledgers, and the same two reversed, on a grid of break-even alignments in [0, 1].
    Each of the two bounds errs with probability at most alpha over the whole record if the innovations are conditionally symmetric OR
    the information-weighted average of their variance never exceeds c times that of s2.  Both bounds hold together with probability 1 - 2 alpha."""

    def __init__(self, alpha=0.05, c=1.5, bets=BETS, grid=41, damped=True):
        self.alpha, self.c, self.damped = alpha, c, damped
        self.g, self.tau = np.asarray(bets, float), np.linspace(0.0, 1.0, grid)
        self._log = np.zeros((2, 2, grid, self.g.size))      # direction (up, reversed), ledger (symmetric, variance), alignment, bet
        self._max = np.zeros((2, 2, grid))
        self.information, self.months, self.informative = 0.0, 0, 0

    def update(self, e, q, s2):
        self.months += 1
        if q == 0:
            return self.lower
        iota = q * q / s2
        z = q * (e - self.tau * q) / s2
        for d, x in enumerate((z, -z)):
            for j, f in enumerate(_factors(x, iota, self.g, self.c, self.damped)):
                self._log[d, j] += f
                self._max[d, j] = np.maximum(self._max[d, j], _logmeanexp(self._log[d, j]))
        self.information += iota
        self.informative += 1
        return self.lower

    def _reached(self, direction):
        return (self._max[direction] >= math.log(1.0 / self.alpha)).all(axis=0)

    @property
    def lower(self):
        """the largest alignment seen so far exceeds this value (0 while the gate is closed)"""
        ok = self._reached(0)
        return float(self.tau[ok].max()) if ok.any() else 0.0

    @property
    def upper(self):
        """the smallest alignment seen so far lies below this value (1 if nothing has been rejected)"""
        ok = self._reached(1)
        return float(self.tau[ok].min()) if ok.any() else 1.0

    @property
    def is_open(self):
        return bool(self._reached(0)[0])

    @property
    def e_values(self):
        return tuple(float(math.exp(_logmeanexp(self._log[0, j])[0])) for j in range(2))

    def state(self, w=1.0):
        up, down = self.is_open and self.lower >= w / 2 - 1e-12, self._reached(1).any() and self.upper <= w / 2 + 1e-12
        if up and down:
            return "unstable"                                # the bounds have crossed: the alignment has changed
        return "useful at some time" if up else "not useful at all times" if down else "undecided"


# ---------------------------------------------------------------- claims about the average over the record
class AverageGain:
    """Time-uniform bounds for the average alignment sum b theta / sum b with loss weights b, whatever the path of the alignment.
    weight="information": b = q^2 / s2, risk in units of the variance.  weight="raw": b = q^2, plain squared error.
    centre: a number in [0, 1], or "running" for the prior-based weight from the months before the current one (sceptical prior, s0 = 1 / 1.645).
    Requires that the variance of the baseline error plus q^2 times the squared distance of the alignment from the centre never exceeds c times s2 on weighted
    average.  For the lower bound only months with an alignment below the centre add such a distance, for the upper bound only months with one above it."""

    def __init__(self, alpha=0.05, c=1.5, weight="information", steps=8, centre=0.0):
        self.alpha, self.c, self.weight, self.steps, self.centre = alpha, c, weight, steps, centre
        self._log, self.B, self.A, self.months, self.bets = np.zeros((2, steps)), 0.0, 0.0, 0, None
        self._num, self._den = 0.0, 1.645 ** 2

    def update(self, e, q, s2):
        self.months += 1
        if q == 0:
            return
        x, b, v = (q * e / s2, q * q / s2, q * q / s2) if self.weight == "information" else (q * e, q * q, q * q * s2)
        if self.bets is None:
            self.bets = b / v * 2.0 ** (1 - np.arange(self.steps))
        centre = min(1.0, max(0.0, self._num / self._den)) if self.centre == "running" else float(self.centre)
        for d, s in enumerate((1.0, -1.0)):
            self._log[d] += _logK(s * self.bets * (x - centre * b)) - 0.5 * self.c * self.bets ** 2 * v
        self.B += b
        self.A += centre * b
        self._num += q * e / s2
        self._den += q * q / s2

    def bounds(self):
        """(lower, upper) bound for the average alignment up to now"""
        if self.B == 0:
            return -math.inf, math.inf
        out, h = [], math.log(1.0 / self.alpha)
        for D in self._log:
            g = self.bets * self.B
            lo, hi = ((D - h - math.log(self.steps)) / g).max(), ((D - h) / g).max()
            for _ in range(100):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if _logmeanexp(D - mid * g) >= h else (lo, mid)
            out.append((lo + hi) / 2)
        return float(self.A / self.B + out[0]), float(self.A / self.B - out[1])

    def gain(self, w):
        """(lower, upper) bound for the average reduction in risk per month from constant exposure w; holds for all w at once"""
        lo, up = self.bounds()
        b = self.B / max(self.months, 1)
        return b * (2 * w * lo - w * w), b * (2 * w * up - w * w)


# ---------------------------------------------------------------- the complete rule
class Monitor:
    """WATCHING  exposure 0.  Gate number k runs with error probability alpha / 2^k.
       EXPOSED   a gate has opened.  It stays in use, and gate k + 1 starts from scratch.  exposure = largest lower bound of the gates in use, at
                 most cap.  The exposure ends when no further gate has opened for `expiry` months, so only new evidence can renew it, or when
                 reversed ledgers reject, at level alpha_close, the claim that it has helped in every active month since it began.
       STOPPED   entered from WATCHING when the claim that exposure `target` helps in every active month is rejected (upper <= target / 2).
                 Exposure stays 0; taking the correction up again needs a new plan with its own error budget.
    If the correction is never useful, some opening ever occurs with probability at most alpha.  An exposure that keeps helping is closed by the
    reversed ledgers with probability at most alpha_close."""

    def __init__(self, alpha=0.05, alpha_close=0.10, cap=1.0, target=1.0, stop=True, expiry=60, c=1.5, damped=True):
        self.alpha, self.alpha_close, self.cap, self.target, self.stop, self.c, self.damped = alpha, alpha_close, cap, target, stop, c, damped
        self.expiry = math.inf if expiry is None else expiry
        self.state, self.k, self.exposure, self.log, self.used, self.until = "watching", 0, 0.0, [], [], 0
        self.expired, self.closed = 0, 0
        self._new_gate()

    def _new_gate(self):
        self.k += 1
        self.gate = EvidenceGate(self.alpha / 2 ** self.k, self.c, damped=self.damped)

    def _end(self):
        self.state, self.used = "watching", []

    def update(self, e, q, s2):
        """record one month (the exposure in force was self.exposure) and return the exposure for the next one"""
        month = len(self.log) + 1
        if self.state != "stopped":
            for g in (*self.used, self.gate):
                g.update(e, q, s2)
            if self.state == "exposed" and q != 0:
                z = -q * (e - self.exposure / 2 * q) / s2
                for j, f in enumerate(_factors(z, q * q / s2, self.gate.g, self.c, self.damped)):
                    self._close[j] += f
                self._reached |= _logmeanexp(self._close) >= math.log(1.0 / self.alpha_close)
                if self._reached.all():
                    self.closed += 1
                    self._end()
            if self.gate.is_open:
                if self.state == "watching":
                    self.state, self._close, self._reached = "exposed", np.zeros((2, self.gate.g.size)), np.zeros(2, bool)
                self.used.append(self.gate)
                self.until = month + self.expiry
                self._new_gate()
            elif self.state == "exposed" and month >= self.until:
                self.expired += 1
                self._end()
            elif self.state == "watching" and self.stop and self.gate.upper <= self.target / 2 + 1e-12:
                self.state = "stopped"
        self.exposure = min(self.cap, max(g.lower for g in self.used)) if self.state == "exposed" else 0.0
        self.log.append((month, self.state, self.k, self.exposure))
        return self.exposure


def _z(p):
    """standard normal quantile by bisection on math.erf"""
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p else (lo, mid)
    return (lo + hi) / 2


def main(path):
    d = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    print("before any outcome:", design_check(d["q"], d["s2"]))
    gate, avg, mon = EvidenceGate(), AverageGain(), Monitor()
    for i, r in enumerate(d, 1):
        e, q, s2 = float(r["e"]), float(r["q"]), float(r["s2"])
        gate.update(e, q, s2), avg.update(e, q, s2), mon.update(e, q, s2)
        if i % 12 == 0 or i == len(d):
            lo, up = avg.bounds()
            print(f"month {i:4d}  information {gate.information:7.1f}  largest alignment above {gate.lower:.3f}, smallest below {gate.upper:.3f}  average between {lo:6.2f} and {up:5.2f}  full exposure: {gate.state(1.0)}  monitor: {mon.state}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
