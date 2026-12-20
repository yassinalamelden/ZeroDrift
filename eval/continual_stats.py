"""Statistics for the continual learning study."""
from math import sqrt


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denominator = 1 + z**2 / n
    center = p + z**2 / (2 * n)
    margin = z * sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return max(0.0, (center - margin) / denominator), min(1.0, (center + margin) / denominator)
