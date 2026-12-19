"""Exact Shor probability verification and analytic phase estimation (Python 3)."""

from collections import Counter
from fractions import Fraction
from math import gcd, prod, pi, sin
from functools import lru_cache


def factor(n):
    """Trial division, used ONLY for computing the theoretical prediction."""
    factors = {}
    p = 2
    while p * p <= n:
        while n % p == 0:
            factors[p] = factors.get(p, 0) + 1
            n //= p
        p += 1
    if n > 1:
        factors[n] = factors.get(n, 0) + 1
    return factors


def v2(n):
    assert n > 0
    t = 0
    while n % 2 == 0:
        n //= 2
        t += 1
    return t


def theory(n):
    """Return totient and counts of odd-order, minus-one, successful units."""
    f = factor(n)
    phi = prod((p - 1) * p ** (e - 1) for p, e in f.items())
    b = f.get(2, 0)
    s = [v2(p - 1) for p in f if p != 2]
    M = 2 ** (max(b - 1, 0) + sum(s))
    odd = phi // M
    if b >= 2:
        minus = odd
    elif s:
        minus = odd * sum(2 ** (len(s) * j) for j in range(min(s)))
    else:  # N = 2; no even-order elements.
        minus = 0
    good = phi - odd - minus
    return phi, odd, minus, good


def order(a, n):
    """Compute exact order by repeated multiplication; no factorization input."""
    if gcd(a, n) != 1:
        raise ValueError("a is not a unit")
    r, x = 1, a % n
    while x != 1:
        x = x * a % n
        r += 1
    return r


def classify(a, n):
    """Enumerate the actual branches of one trial."""
    d = gcd(a, n)
    if d == n:
        return "invalid"
    if d > 1:
        return "gcd"
    r = order(a, n)
    if r % 2:
        return "odd"
    x = pow(a, r // 2, n)
    assert x != 1 and pow(x, 2, n) == 1
    if x == n - 1:
        return "minus"
    assert any(1 < gcd(x + sign, n) < n for sign in (-1, 1))
    return "good"


def enumerate_bases(n, start=0):
    return Counter(classify(a, n) for a in range(start, n))


def probabilities(n):
    phi, odd, minus, good = theory(n)
    return (Fraction(good, phi), Fraction(good, n),
            Fraction(n - 1 - phi + good, n - 2))


def direct_recovery(r):
    """Exact phase j/r yields denominator r iff gcd(j,r)=1."""
    return Fraction(sum(gcd(j, r) == 1 for j in range(r)), r)


@lru_cache(maxsize=None)
def finite_recovery(r, n, t):
    """Probability of direct recovery from ideal t-bit phase estimation.

    This is a distribution calculation, not a Qiskit circuit simulation.
    The benchmark checks whether rational reconstruction returns the true r.
    """
    Q = 2 ** t
    good_mass = total_mass = 0.0
    for y in range(Q):
        # Compute the mixture over the r equally likely eigenphases.
        mass = 0.0
        for j in range(r):
            d = Q * j - r * y
            # The phase difference is d / (Q*r).
            if d % (Q * r) == 0:
                term = 1.0
            elif d % r == 0:
                term = 0.0
            else:
                term = (sin(pi * (d % (2 * r)) / r) /
                        (Q * sin(pi * d / (Q * r)))) ** 2
            mass += term / r
        total_mass += mass
        if Fraction(y, Q).limit_denominator(n - 1).denominator == r:
            good_mass += mass
    assert abs(total_mass - 1) < 1e-9, (r, n, t, total_mass)
    return good_mass


def phase_adjusted(n, t=None):
    """Full trial including GCD success and direct order recovery only."""
    weights = Counter()
    direct = 0
    for a in range(2, n):
        kind = classify(a, n)
        if kind == "gcd":
            direct += 1
        elif kind == "good":
            weights[order(a, n)] += 1
    if t is None:
        return (Fraction(direct) + sum(c * direct_recovery(r)
                                       for r, c in weights.items())) / (n - 2)
    return (direct + sum(c * finite_recovery(r, n, t)
                         for r, c in weights.items())) / (n - 2)


def main():
    tested = 0
    tested_bases = 0
    zero = []
    corrected_cases = 0
    for n in range(4, 1001):
        if sum(factor(n).values()) < 2:
            continue
        phi, odd, minus, good = theory(n)
        counts = enumerate_bases(n)
        actual = (counts["odd"], counts["minus"], counts["good"])
        assert actual == (odd, minus, good), (n, actual, (odd, minus, good))
        assert counts["gcd"] == n - 1 - phi
        assert counts["invalid"] == 1
        assert counts["odd"] + counts["minus"] + counts["good"] == phi
        # Removing 0 and 1 leaves all successful bases unchanged.
        restricted = enumerate_bases(n, 2)
        q, route, full = probabilities(n)
        assert q == Fraction(counts["good"], phi)
        assert route == Fraction(counts["good"], n)
        assert full == Fraction(restricted["gcd"] + restricted["good"], n - 2)
        assert full > 0
        if good == 0:
            zero.append(n)
        if n % 4 == 2 and good > 0:
            # The uncorrected Theorem 6.2 evaluates the coprimality
            # factor of the odd part rather than that of n.
            m = n // 2
            paper_value = probabilities(m)[1]
            assert paper_value == 2 * route
            corrected_cases += 1
        tested += 1
        tested_bases += n
    print(f"Verified {tested} composite moduli (4 <= N <= 1000).")
    print(f"Enumerated {tested_bases} residue classes in the first pass.")
    print(f"Nonzero-probability N=2m cases with missing factor 1/2: {corrected_cases}")
    print(f"Zero order-route cases: {len(zero)}")
    print("N | phi | odd | minus | good | q_N | route/N | full")
    for n in (4, 8, 9, 15, 18, 21, 25, 30, 35, 45, 65, 85, 105, 255):
        print(n, *theory(n), *probabilities(n), sep=" | ")
    print("All exact assertions passed.")
    print("Phase analysis (no quantum SDK):")
    print("N | ideal exact order | exact phase | t=6 | t=8 | t=10 | t=12")
    for n in (15, 21, 35, 65):
        ideal = probabilities(n)[2]
        exact_phase = phase_adjusted(n)
        finite = [phase_adjusted(n, t) for t in (6, 8, 10, 12)]
        print(n, ideal, exact_phase, *[f"{v:.6f}" for v in finite], sep=" | ")
    # Standard register size: smallest t with N^2 <= 2^t.
    print("N | t* | full-trial probability at t*")
    for n in (15, 21, 35, 65):
        ts = (n * n - 1).bit_length()
        print(n, ts, f"{phase_adjusted(n, ts):.6f}", sep=" | ")
    # For r a power of two and enough bits, phase outcomes are exact.
    assert abs(finite_recovery(4, 15, 8) - 0.5) < 1e-12
    assert abs(finite_recovery(2, 15, 8) - 0.5) < 1e-12
    print("All phase distributions normalized and exact-grid checks passed.")


if __name__ == "__main__":
    main()
