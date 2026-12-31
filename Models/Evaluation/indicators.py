"""评价类模型通用的指标预处理工具。

包含三类操作：
1. 正向化：把极小型、中间型、区间型指标统一转换为极大型指标。
2. 标准化：向量归一化（TOPSIS 使用）、极差标准化（熵权法非负化使用）。
3. 排名辅助函数。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

IndicatorKind = Literal["benefit", "cost", "target", "interval"]

# 指标类型的中文名称，便于输出和阅读
KIND_NAMES: dict[str, str] = {
    "benefit": "极大型（越大越好）",
    "cost": "极小型（越小越好）",
    "target": "中间型（接近最佳值最好）",
    "interval": "区间型（落在最佳区间最好）",
}


def positive_transform(
    x: ArrayLike,
    kind: IndicatorKind = "benefit",
    *,
    best: float | None = None,
    interval: tuple[float, float] | None = None,
) -> NDArray[np.float64]:
    """对一维指标向量进行正向化，统一转为极大型指标。

    参数
    ----
    x:
        长度为样本数的一维数组。
    kind:
        ``"benefit"`` 极大型（保持不变）；
        ``"cost"`` 极小型（使用 max - x）；
        ``"target"`` 中间型（最接近 ``best`` 最好）；
        ``"interval"`` 区间型（落在 ``[a, b]`` 内最好）。
    best:
        中间型指标的最佳值，仅在 ``kind="target"`` 时使用。
    interval:
        区间型指标的最佳区间 ``(a, b)``，仅在 ``kind="interval"`` 时使用。

    说明
    ----
    - 极小型指标也可用 ``1 / x``（要求 x > 0），这里默认使用 ``max - x``。
    - 若中间型/区间型指标的所有值已经一样好（M = 0），则返回全 1。
    """
    values = np.asarray(x, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("x 必须是非空一维数组")
    if not np.all(np.isfinite(values)):
        raise ValueError("x 中包含 NaN 或无穷大")

    if kind == "benefit":
        return values.copy()

    if kind == "cost":
        # 极小型：max - x，把最小值变成最大值
        return values.max() - values

    if kind == "target":
        if best is None:
            raise ValueError("中间型指标必须通过 best 指定最佳值")
        best = float(best)
        m = np.max(np.abs(values - best))
        if np.isclose(m, 0.0):
            return np.ones_like(values)
        return 1.0 - np.abs(values - best) / m

    if kind == "interval":
        if interval is None:
            raise ValueError("区间型指标必须通过 interval 指定最佳区间 (a, b)")
        a, b = map(float, interval)
        if a > b:
            raise ValueError("区间型指标要求 a <= b")
        m = max(a - values.min(), values.max() - b, 0.0)
        if np.isclose(m, 0.0):
            return np.ones_like(values)
        transformed = np.ones_like(values)
        below = values < a
        transformed[below] = 1.0 - (a - values[below]) / m
        above = values > b
        transformed[above] = 1.0 - (values[above] - b) / m
        return transformed

    raise ValueError(f"未知的指标类型：{kind!r}")


def positive_transform_matrix(
    X: ArrayLike,
    kinds: Sequence[IndicatorKind],
    params: Sequence[float | tuple[float, float] | None] | None = None,
) -> NDArray[np.float64]:
    """对决策矩阵 X（行=方案，列=指标）逐列正向化。

    ``kinds`` 与列一一对应；``params`` 为每列的参数：
    中间型填最佳值 best，区间型填 ``(a, b)``，其余填 ``None``。
    """
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("X 必须是二维矩阵（行=方案，列=指标）")
    n, m = matrix.shape
    if len(kinds) != m:
        raise ValueError(f"kinds 的长度应为 {m}，实际为 {len(kinds)}")
    if params is None:
        params = [None] * m
    if len(params) != m:
        raise ValueError(f"params 的长度应为 {m}，实际为 {len(params)}")

    result = np.empty((n, m), dtype=float)
    for j, (kind, param) in enumerate(zip(kinds, params, strict=True)):
        column = matrix[:, j]
        if kind == "target":
            result[:, j] = positive_transform(column, kind, best=param)  # type: ignore[arg-type]
        elif kind == "interval":
            result[:, j] = positive_transform(column, kind, interval=param)  # type: ignore[arg-type]
        else:
            result[:, j] = positive_transform(column, kind)
    return result


def vector_normalize(X: ArrayLike) -> NDArray[np.float64]:
    """按列做向量归一化（TOPSIS 标准化）。

    公式：z_ij = x_ij / sqrt(sum_i x_ij^2)。
    """
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("X 必须是二维矩阵")
    norms = np.sqrt(np.sum(matrix**2, axis=0))
    if np.any(norms == 0):
        raise ValueError("存在全为 0 的列，无法进行向量归一化")
    return matrix / norms


def minmax_normalize(X: ArrayLike) -> NDArray[np.float64]:
    """按列做极差标准化，把每列缩放到 [0, 1]。

    若某列所有值相同（极差为 0），该列返回全 0。
    """
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("X 必须是二维矩阵")
    low = matrix.min(axis=0)
    span = matrix.max(axis=0) - low
    result = np.zeros_like(matrix)
    np.divide(matrix - low, span, out=result, where=span > 0)
    return result


def rank_descending(scores: ArrayLike) -> NDArray[np.int64]:
    """按得分从高到低排名（1 为最高名次，并列取相同名次）。

    例如 [0.9, 0.9, 0.5] 返回 [1, 1, 3]。
    """
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1:
        raise ValueError("scores 必须是一维数组")
    return 1 + (values[:, None] < values[None, :]).sum(axis=1)


if __name__ == "__main__":
    # 小型自检：与文档中的正向化例子对应
    print("极小型示例（违纪次数）：", positive_transform([2, 1, 0], "cost"))
    print("中间型示例（pH，best=7）：", positive_transform([6, 7, 8, 9], "target", best=7))
    print(
        "区间型示例（体温，interval=(36, 37)）：",
        positive_transform([35.2, 35.8, 36.6, 37.1, 38.4], "interval", interval=(36, 37)),
    )
