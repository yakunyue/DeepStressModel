from __future__ import annotations

from typing import Iterable, List, Optional


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return 0.0
    return float(sum(vals)) / float(len(vals))


def trimmed_mean_drop_1(values: List[float]) -> float:
    """
    截尾均值：去掉最好和最差各 1 条后求均值。
    - n < 3 时退化为普通均值（否则无样本可算）
    """
    if not values:
        return 0.0
    if len(values) < 3:
        return mean(values)

    vals = sorted(float(v) for v in values)
    core = vals[1:-1]
    return mean(core)


def percentile_nearest_rank(values: List[float], p: float) -> float:
    """
    最近秩（Nearest-rank）分位数：
    - p in [0, 100]
    - 结果取排序后第 ceil(p/100 * n) 个（1-indexed）
    """
    if not values:
        return 0.0
    if p <= 0:
        return float(min(values))
    if p >= 100:
        return float(max(values))

    vals = sorted(float(v) for v in values)
    n = len(vals)
    # ceil(p/100 * n) - 1
    import math

    k = int(math.ceil((p / 100.0) * n)) - 1
    k = max(0, min(n - 1, k))
    return float(vals[k])

