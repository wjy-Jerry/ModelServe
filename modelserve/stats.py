"""Nearest-rank percentiles for finite benchmark samples."""
import math


def percentiles(numbers):
    if not numbers:
        return {}
    ordered = sorted(numbers)
    return {f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] for p in (50, 95, 99)}
