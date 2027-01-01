"""Independent merger cascade with whole mergers, for checking the engine's cascade.

Plain NumPy, no engine imports. Each step draws two different black holes uniformly and
accepts the merger with probability pairing(m1, m2) / pairing_max. The remnant is kept with
probability 1 / (1 + exp((v_kick - v_esc) / width)). Spins are isotropic. A merger uses up
one black hole if the remnant is kept and two if it is ejected; the cascade stops when the
used-up fraction reaches `depletion`.

Remnants: recoil from Lousto & Zlochower (arXiv:0904.3541) with a random superkick phase,
radiated energy from Barausse, Morozova & Rezzolla (arXiv:1206.3803), spin from
Barausse & Rezzolla (arXiv:0904.2577).

    python tests/reference/exact_cascade.py

prints fractions of mergers for synthetic natal masses and a (4 eta)^2 pairing law.
To compare an engine, call simulate() with the same natal draws and pairing law. Its time
ordering is the merger sequence, so select on column DEPTH to compare at a shallower depth.
"""
import math

import numpy as np

M1, M2, G1, G2, KEPT, V_KICK, DEPTH = range(7)  # columns returned by simulate()


def kick(m1, m2, a1, a2, c1, c2, dphi, phase):
    """Recoil in km/s. c = cosine of spin tilt, dphi = angle between in-plane spins."""
    if m1 < m2:
        m1, m2, a1, a2, c1, c2 = m2, m1, a2, a1, c2, c1
    q = m2 / m1
    eta = q / (1 + q) ** 2
    v_m = 1.2e4 * eta**2 * (1 - q) / (1 + q) * (1 - 0.93 * eta)
    v_perp = 6.9e3 * eta**2 / (1 + q) * (a1 * c1 - q * a2 * c2)
    s1, s2 = a1 * math.sqrt(1 - c1 * c1), a2 * math.sqrt(1 - c2 * c2)
    in_plane = math.sqrt(max(0.0, s1 * s1 + (q * s2) ** 2 - 2 * q * s1 * s2 * math.cos(dphi)))
    v_par = 6.0e4 * eta**2 / (1 + q) * in_plane * math.cos(phase)
    cross = 2 * v_m * v_perp * math.cos(math.radians(145))
    return math.sqrt(max(0.0, v_m**2 + v_perp**2 + cross + v_par**2))


def final_mass(m1, m2, a1, a2, c1, c2):
    total = m1 + m2
    eta = m1 * m2 / total**2
    a = (m1 * m1 * a1 * c1 + m2 * m2 * a2 * c2) / total**2
    z1 = 1 + (1 - a * a) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3))
    z2 = math.sqrt(3 * a * a + z1 * z1)
    r = 3 + z2 - math.copysign(1, a) * math.sqrt(max(0.0, (3 - z1) * (3 + z1 + 2 * z2)))
    e = math.sqrt(1 - 2 / (3 * r))
    return total * (1 - (1 - e) * eta
                    - 4 * eta**2 * (4 * 0.04827 + 16 * 0.01707 * a * (a + 1) + e - 1))


def final_spin(m1, m2, a1, a2, c1, c2, dphi):
    if m1 < m2:
        m1, m2, a1, a2, c1, c2 = m2, m1, a2, a1, c2, c1
    q = m2 / m1
    eta, q2 = q / (1 + q) ** 2, q * q
    dot = a1 * a2 * (c1 * c2 + math.sqrt((1 - c1 * c1) * (1 - c2 * c2)) * math.cos(dphi))
    s2 = a1 * a1 + a2 * a2 * q2 * q2 + 2 * dot * q2
    along = a1 * c1 + a2 * c2 * q2
    ell = (2 * math.sqrt(3) - 3.5171 * eta + 2.5763 * eta**2
           - 0.1229 / (1 + q2) ** 2 * s2
           + (0.4537 * eta - 2.8904 + 2) / (1 + q2) * along)
    return min(0.999, math.sqrt(max(0.0, s2 + 2 * along * ell * q + ell**2 * q2)) / (1 + q) ** 2)


def simulate(mass, spin, pairing, pairing_max, depletion, rng, v_esc=1000.0, width=50.0):
    """Return one row per merger (columns above; m1 >= m2). v_esc=None keeps every remnant.

    pairing(m1, m2) takes two floats and must be symmetric and at most pairing_max.
    """
    pool = [(float(m), float(a), 1) for m, a in zip(mass, spin)]
    n, used, rows = len(pool), 0, []
    while used < depletion * n and len(pool) > 1:
        i, j = rng.integers(len(pool), size=2)
        if i == j:
            continue
        (m1, a1, g1), (m2, a2, g2) = sorted((pool[i], pool[j]), reverse=True)
        rate = pairing(m1, m2)
        if rate > pairing_max * (1 + 1e-12):
            raise ValueError(f"pairing({m1}, {m2}) = {rate} exceeds pairing_max")
        if rng.random() * pairing_max > rate:
            continue
        c1, c2 = rng.uniform(-1, 1, 2)
        dphi, phase = rng.uniform(0, 2 * math.pi, 2)
        v = kick(m1, m2, a1, a2, c1, c2, dphi, phase)
        kept = v_esc is None or rng.random() < 0.5 * (1 - math.tanh((v - v_esc) / (2 * width)))
        for k in sorted((i, j), reverse=True):
            pool[k] = pool[-1]
            pool.pop()
        if kept:
            pool.append((final_mass(m1, m2, a1, a2, c1, c2),
                         final_spin(m1, m2, a1, a2, c1, c2, dphi), max(g1, g2) + 1))
        used += 1 if kept else 2
        rows.append((m1, m2, g1, g2, kept, v, used / n))
    return np.array(rows, float).reshape(-1, 7)


def synthetic_natal(n, rng):
    """0.95 N(9, 1.5) + 0.05 N(33, 4) solar masses in [5, 45]; half-normal spins, width 0.15."""
    m = np.empty(0)
    while len(m) < n:
        x = np.where(rng.random(n) < 0.95, rng.normal(9, 1.5, n), rng.normal(33, 4, n))
        m = np.r_[m, x[(x > 5) & (x < 45)]]
    return m[:n], np.minimum(np.abs(rng.normal(0, 0.15, n)), 0.99)


def equal_mass_pairing(m1, m2):
    return (4 * m1 * m2 / (m1 + m2) ** 2) ** 2


def summary(rows, depth):
    r = rows[rows[:, DEPTH] <= depth]
    gen, later = np.maximum(r[:, G1], r[:, G2]), r[:, KEPT][np.maximum(r[:, G1], r[:, G2]) > 1]
    return [(r[:, M1] > 60).mean(), (gen == 2).mean(), (gen == 3).mean(), (gen >= 4).mean(),
            (r[:, M2] < 0.5 * r[:, M1]).mean(), later.mean()]


if __name__ == "__main__":
    print("v_esc depth |  m1>60  gen=2  gen=3  gen>=4  q<0.5  retained when gen>=2")
    for v_esc in (1000.0, 300.0, None):
        runs = []
        for seed in range(12):
            rng = np.random.default_rng(seed)
            runs.append(simulate(*synthetic_natal(8000, rng), equal_mass_pairing, 1.0, 0.95,
                                 rng, v_esc))
        for depth in (0.45, 0.85, 0.95):
            x = np.array([summary(r, depth) for r in runs])
            print(v_esc, depth, "|", " ".join(
                f"{a:.4f}+-{b:.4f}" for a, b in zip(x.mean(0), x.std(0, ddof=1) / 12**0.5)))
