from __future__ import annotations

from math import gcd, isqrt

DEFAULT_MODULUS = 64
REFERENCE_SHIFTS = (8, 19, 53, 56)


def is_prime(n: int) -> bool:
    n = int(n)
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    for d in range(3, isqrt(n) + 1, 2):
        if n % d == 0:
            return False
    return True


def v2(n: int) -> int:
    n = abs(int(n))
    if n == 0:
        raise ValueError("v2(0) is undefined")
    k = 0
    while n % 2 == 0:
        n //= 2
        k += 1
    return k


def shift_record(delta: int, modulus: int = DEFAULT_MODULUS) -> dict:
    d = int(delta) % int(modulus)
    m = int(modulus)
    if m <= 1:
        raise ValueError("modulus must exceed 1")
    return {
        "delta": d,
        "modulus": m,
        "additive_inverse": (-d) % m,
        "gcd_with_modulus": gcd(d, m),
        "is_prime": is_prime(d),
        "v2": None if d == 0 else v2(d),
        "is_unit_mod_modulus": gcd(d, m) == 1,
    }


def reference_shift_audit(modulus: int = DEFAULT_MODULUS) -> dict:
    m = int(modulus)
    rows = [shift_record(d, m) for d in REFERENCE_SHIFTS]
    relations = {
        "56_is_minus_8_mod_64": (56 - (-8)) % m == 0,
        "53_is_8_minus_19_mod_64": (53 - (8 - 19)) % m == 0,
        "19_and_53_are_prime": is_prime(19) and is_prime(53),
        "8_is_2_cubed": 8 == 2**3,
        "56_is_2_cubed_times_7": 56 == 2**3 * 7,
        "generated_from_8_and_19": {
            "8": 8 % m,
            "56": (-8) % m,
            "19": 19 % m,
            "53": (8 - 19) % m,
        },
    }
    return {
        "schema": "PHASENAV_TELESCOPE_SHIFT_ARITHMETIC_AUDIT_V8A",
        "status": "EXACT_ARITHMETIC_ONLY",
        "modulus": m,
        "reference_shifts": list(REFERENCE_SHIFTS),
        "rows": rows,
        "relations": relations,
        "claim_boundary": (
            "The listed congruences, gcd values, 2-adic valuations, and primality labels are exact arithmetic facts. "
            "No causal, physical, spectral, or prime-generation mechanism is asserted by this audit."
        ),
    }
