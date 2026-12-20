#!/usr/bin/env python3
"""Independent exact checks for the 2027 Coherence Time registration examples.

Verifies three claims using Python's standard library and exact integer/rational
arithmetic only:
1. Exhaustive word enumeration for d=1..3, n=1..4 with single hit symbol 0 in
   {0, ..., 2^d - 1}, comparing empirical hit fractions against the closed forms
   for fresh independent attempts and repeated single-sample visits.
2. Exact decimal hit-rate table for d=1..5 at n=8 (fresh vs repeated).
3. Exact integer verification of the dyadic median law Fits(2^k, d) <-> d <= k
   for k=1..7, d=0..9 (and the repetition cap d <= 1).
"""

from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path
import re
from itertools import product


def fresh_hit_rate(d: int, n: int) -> Fraction:
    """Closed-form hit probability 1 - (1 - 2^-d)^n for n fresh attempts."""
    m = 1 << d
    return Fraction(m**n - (m - 1) ** n, m**n)


def repeated_hit_rate(d: int, n: int) -> Fraction:
    """Closed-form hit probability 2^-d for n>0 copies of a single draw."""
    if n <= 0:
        return Fraction(0, 1)
    return Fraction(1, 1 << d)


def dyadic_decimal(value: Fraction) -> str:
    """Format a dyadic rational (denominator 2^p) as an exact decimal string."""
    num, den = value.numerator, value.denominator
    if den <= 0 or (den & (den - 1)) != 0:
        raise ValueError(f"Expected power-of-two denominator, got {value}")
    if num < 0:
        return "-" + dyadic_decimal(-value)
    power = den.bit_length() - 1
    if power == 0:
        return str(num)
    scaled = num * (5**power)
    whole, frac = divmod(scaled, 10**power)
    return f"{whole}.{frac:0{power}d}"


def check_exhaustive_words() -> int:
    """Enumerate all fresh and repeated words for d=1..3, n=1..4."""
    checked_pairs = 0
    for d in range(1, 4):
        m = 1 << d
        for n in range(1, 5):
            fresh_total = 0
            fresh_hits = 0
            for word in product(range(m), repeat=n):
                fresh_total += 1
                if 0 in word:
                    fresh_hits += 1

            expected_fresh = fresh_hit_rate(d, n)
            assert fresh_total == m**n
            assert Fraction(fresh_hits, fresh_total) == expected_fresh
            assert (2 * (fresh_total - fresh_hits) <= fresh_total) == (
                expected_fresh >= Fraction(1, 2)
            )

            repeated_total = 0
            repeated_hits = 0
            for symbol in range(m):
                word = (symbol,) * n
                repeated_total += 1
                if 0 in word:
                    repeated_hits += 1

            expected_repeated = repeated_hit_rate(d, n)
            assert repeated_total == m
            assert Fraction(repeated_hits, repeated_total) == expected_repeated
            if n == 1:
                assert expected_fresh == expected_repeated
            else:
                assert expected_fresh > expected_repeated

            checked_pairs += 1
    return checked_pairs


def print_n8_table() -> None:
    """Print exact decimal hit rates at n=8 for d=1..5 (fresh vs repeated)."""
    n = 8
    rows = []
    for d in range(1, 6):
        m = 1 << d
        fresh_dec = dyadic_decimal(fresh_hit_rate(d, n))
        rep_dec = dyadic_decimal(repeated_hit_rate(d, n))
        rows.append((d, m, fresh_dec, rep_dec))

    paper = Path(__file__).with_name("coherence_time_2027.tex").read_text(encoding="utf-8")
    printed = re.findall(
        r"^(\d+)\s*&\s*(\d+)\s*&\s*([\d.]+)\s*&\s*([\d.]+)\s*\\\\",
        paper, re.MULTILINE,
    )
    def rounded(x):
        return str(Decimal(x).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))

    expected = [(str(d), str(m), rounded(f), rounded(r)) for d, m, f, r in rows]
    if printed != expected:
        raise ValueError(f"Manuscript table differs from exact probabilities: {printed}")

    fresh_width = max(len("fresh"), *(len(row[2]) for row in rows))
    print("Exact hit rates at n = 8 (fresh vs repeated):")
    print(f"{'d':>2}  {'2^d':>3}  {'fresh':<{fresh_width}}  repeated")
    for d, m, fresh_dec, rep_dec in rows:
        print(f"{d:>2}  {m:>3}  {fresh_dec:<{fresh_width}}  {rep_dec}")


def check_dyadic_median() -> int:
    """Verify 2*(2^d - 1)^(2^k) <= (2^d)^(2^k) iff d <= k for k=1..7, d=0..9."""
    checked = 0
    for k in range(1, 8):
        n = 1 << k
        for d in range(0, 10):
            m = 1 << d
            fits = 2 * (m - 1) ** n <= m**n
            assert fits == (d <= k), f"dyadic median mismatch at k={k}, d={d}"
            checked += 1

    for d in range(0, 10):
        m = 1 << d
        fits_repeated = 2 * (m - 1) <= m
        assert fits_repeated == (d <= 1), f"repetition cap mismatch at d={d}"

    return checked


def main() -> None:
    assert all(fresh_hit_rate(3, n) < Fraction(1, 2) for n in range(6))
    assert fresh_hit_rate(3, 6) > Fraction(1, 2)
    pairs = check_exhaustive_words()
    print(f"OK: exhaustive word enumeration matched closed forms ({pairs} (d, n) pairs, d=1..3, n=1..4)")
    print()
    print_n8_table()
    print()
    dyadic_cases = check_dyadic_median()
    print(f"OK: dyadic median verified by integer arithmetic ({dyadic_cases} (k, d) pairs, k=1..7, d=0..9)")


if __name__ == "__main__":
    main()
