"""Free energy over distinct physical representatives of the same logical outcome."""
import json
import math
import statistics
from functools import lru_cache

from cohort import R


@lru_cache(maxsize=1)
def choice():
    return json.loads((R/'selection.json').read_text())['choice']


def partition(evidence, temperature):
    """Return T log sum exp(s/T) for log weights s, also supporting the max limit."""
    best = max(evidence)
    if temperature == 0 or len(evidence) == 1:
        return best
    return best + temperature * math.log(math.fsum(
        math.exp((s - best)/temperature) for s in evidence))


def scores(history, method):
    prior, reverse, discount, temperature = method
    # The two approximate likelihood factorizations have a shot-dependent offset.
    # Anchor the B-only reverse view using the median offset of distinct supports.
    shifts = {}
    if reverse:
        for stage in history['B']:
            for k, u, j, back, support, entropy, n in stage:
                shifts.setdefault(support, back - j)
    center = statistics.median(shifts.values()) if shifts else 0.
    classes = {}
    for name in ('A', 'B'):
        for stage in history[name]:
            top = max(r[1] for r in stage)
            for k, u, j, back, support, entropy, n in stage:
                value = j + prior*(u - top) - discount*entropy
                if back is not None and reverse:
                    value += reverse*(back - j - center)
                # Re-observing an identical projected Z support cannot add mass.
                by_support = classes.setdefault(k, {})
                if support not in by_support or value > by_support[support]:
                    by_support[support] = value
    return {k: partition(d.values(), temperature) for k, d in classes.items()}


def rank(history, method):
    free = scores(history, method)
    return sorted(free, key=lambda k: -free[k])
