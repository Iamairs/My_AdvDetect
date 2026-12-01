"""DoFA paper's final Pareto-front selection, distinct from NSGA-II search."""
from __future__ import annotations

import math


def select_front(front):
    if not front:
        raise ValueError('Empty DoFA Pareto front')
    if len(front) == 2:
        # The paragraph preceding Eq.16 explicitly gives this special case.
        return max(front,key=lambda row:row['auroc'])
    # A single row returns itself. For exactly three rows the paper leaves a
    # textual gap (it says >3); apply Eq.16 as the declared interpretation.
    return min(front,key=lambda row:math.hypot(row['subsamples'],row['auroc']))
