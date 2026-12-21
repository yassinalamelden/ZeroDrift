from functools import cache

from thrember import PEFeatureExtractor


@cache
def feature_groups() -> dict[str, slice]:
    """Return the extractor's half-open column ranges in vector order."""
    groups = {}
    start = 0
    for feature in PEFeatureExtractor().features:
        stop = start + feature.dim
        groups[feature.name] = slice(start, stop)
        start = stop
    assert start == 2568, f"Unexpected thrember feature width: {start}"
    return groups
