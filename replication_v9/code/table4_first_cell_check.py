"""Independent check for the first simulated cell of Table 4 in Sequential Reentry.
AI-assisted review code. Requires Python 3 and NumPy >= 1.22.
Run with python Table4_First_Cell_Check.py. No external data are needed.

Normal innovation, theta=1, tau=0, c=1, fixed bet sizes, level=0.05.
Each active month adds 0.1 information units. Inactive months have factor 1
and add zero information, so they can be skipped on this time scale only.
The output uses active information, never calendar months. Crossing times
beyond 400 active months are censored and kept in the denominator.
"""
import numpy as np

N = 10000
HORIZON = 400
STEP = 0.1
BETS = np.array([0.125, 0.25, 0.5, 1.0])
ALPHA = 0.05


def hitting_time(factors):
    # Average four products. Do not form a product of one-step averages.
    capital = np.cumprod(factors, axis=1).mean(axis=-1)
    hit = capital >= 1 / ALPHA
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, HORIZON + 1)


def run(seed):
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, N, 125):
        n = min(N - start, 125)
        z = rng.normal(STEP, np.sqrt(STEP), (n, HORIZON))
        u = z[:, :, None] * BETS
        symmetric = 1 + np.tanh(u)
        k = np.where(u >= -1, 1 + u + u**2 / 2, 0.5)
        variance = k / (1 + BETS**2 * STEP / 2)
        # The ledgers may cross on different dates. Each crossing is permanent.
        samples.append(np.maximum(hitting_time(symmetric), hitting_time(variance)))
    return np.concatenate(samples)


def report(name, t):
    q = np.quantile(t, [0.5, 0.8], method="inverted_cdf")
    if max(q) > HORIZON:
        raise ValueError("The 80th percentile has not been observed.")
    print(f"{name},{len(t)},{q[0]*STEP:.1f},{q[1]*STEP:.1f},"
          f"{(t > HORIZON).sum()},{(t <= 80).mean():.5f}")


if __name__ == "__main__":
    print("seed,paths,median,p80,censored,share_crossed_by_8_units")
    times = []
    for seed in range(20261224, 20261229):
        t = run(seed)
        report(str(seed), t)
        times.append(t)
    report("pooled", np.concatenate(times))
