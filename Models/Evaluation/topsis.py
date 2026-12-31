"""TOPSIS（优劣解距离法 / 逼近理想解排序法）实现。

基本流程：
    原始决策矩阵 X
    -> 按指标类型正向化（全部转为极大型）
    -> 向量归一化得到标准化矩阵 Z
    -> 确定正理想解 Z+ 与负理想解 Z-
    -> 计算加权距离 d+、d- 与相对接近度（得分）S
    -> 排序
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from indicators import (
    IndicatorKind,
    positive_transform_matrix,
    rank_descending,
    vector_normalize,
)


@dataclass(frozen=True)
class TopsisResult:
    """TOPSIS 计算结果。"""

    forward_matrix: NDArray[np.float64]  # 正向化后的矩阵
    standardized_matrix: NDArray[np.float64]  # 向量归一化后的矩阵 Z
    weights: NDArray[np.float64]  # 实际使用的权重
    best: NDArray[np.float64]  # 正理想解 Z+
    worst: NDArray[np.float64]  # 负理想解 Z-
    d_plus: NDArray[np.float64]  # 与正理想解的距离 d+
    d_minus: NDArray[np.float64]  # 与负理想解的距离 d-
    score: NDArray[np.float64]  # 相对接近度（未归一化得分）
    normalized_score: NDArray[np.float64]  # 归一化得分（各方案得分之和为 1）
    rank: NDArray[np.int64]  # 排名（1 为最好）


def _prepare_weights(weights: ArrayLike | None, m: int) -> NDArray[np.float64]:
    """校验并准备权重。

    - 未提供权重：返回全 1 向量，表示等权（与无权重的距离公式一致，得分与权重 1/m 相同）。
    - 提供权重：要求非负且和大于 0，并归一化到和为 1。
    """
    if weights is None:
        return np.ones(m, dtype=float)

    weight_array = np.asarray(weights, dtype=float)
    if weight_array.ndim != 1 or weight_array.size != m:
        raise ValueError(f"weights 的长度应为指标数 {m}，实际为 {weight_array.size}")
    if not np.all(np.isfinite(weight_array)):
        raise ValueError("weights 中包含 NaN 或无穷大")
    if np.any(weight_array < 0):
        raise ValueError("权重不能为负数")
    total = weight_array.sum()
    if total <= 0:
        raise ValueError("权重之和必须大于 0")
    return weight_array / total


def topsis(
    X: ArrayLike,
    kinds: Sequence[IndicatorKind] | None = None,
    weights: ArrayLike | None = None,
    params: Sequence[float | tuple[float, float] | None] | None = None,
) -> TopsisResult:
    """对原始决策矩阵执行 TOPSIS 评价。

    参数
    ----
    X:
        原始决策矩阵，形状为 (n 个方案, m 个指标)。
    kinds:
        每个指标的类型，可选 ``"benefit"``、``"cost"``、``"target"``、``"interval"``；
        省略时全部视为极大型指标。
    weights:
        指标权重；省略时为等权。
    params:
        中间型指标填最佳值，区间型指标填 ``(a, b)``，其余填 ``None``。
    """
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("X 必须是非空二维矩阵（行=方案，列=指标）")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("X 中包含 NaN 或无穷大")

    m = matrix.shape[1]
    if kinds is None:
        kinds = ["benefit"] * m
    if len(kinds) != m:
        raise ValueError(f"kinds 的长度应为指标数 {m}，实际为 {len(kinds)}")

    # 1. 正向化：把所有指标都变成极大型
    forward = positive_transform_matrix(matrix, kinds, params)

    # 2. 标准化：按列做向量归一化
    standardized = vector_normalize(forward)

    # 3. 权重（默认等权，即全 1 向量）
    weight_vector = _prepare_weights(weights, m)

    # 4. 正理想解与负理想解（正向化后每列都是越大越好）
    best = standardized.max(axis=0)
    worst = standardized.min(axis=0)

    # 5. 加权距离
    d_plus = np.sqrt((weight_vector * (standardized - best) ** 2).sum(axis=1))
    d_minus = np.sqrt((weight_vector * (standardized - worst) ** 2).sum(axis=1))

    # 6. 相对接近度（若所有方案完全相同，分母为 0，按 0 处理）
    denominator = d_plus + d_minus
    score = np.divide(
        d_minus,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )

    score_total = score.sum()
    normalized_score = score / score_total if score_total > 0 else np.zeros_like(score)
    rank = rank_descending(score)

    return TopsisResult(
        forward_matrix=forward,
        standardized_matrix=standardized,
        weights=weight_vector,
        best=best,
        worst=worst,
        d_plus=d_plus,
        d_minus=d_minus,
        score=score,
        normalized_score=normalized_score,
        rank=rank,
    )


def main() -> None:
    names = ["小明同学", "H.H", "Struck"]
    indicators = ["高代成绩", "竞赛得分", "违纪次数"]
    X = np.array(
        [
            [80, 90, 2],
            [90, 85, 1],
            [89, 80, 0],
        ],
        dtype=float,
    )
    kinds: list[IndicatorKind] = ["benefit", "benefit", "cost"]

    result = topsis(X, kinds=kinds)

    print("=" * 72)
    print("TOPSIS 示例：期末总评")
    print("=" * 72)

    print("\n[1] 正向化后的矩阵")
    forward_df = pd.DataFrame(result.forward_matrix, columns=indicators)
    forward_df.insert(0, "姓名", names)
    print(forward_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n[2] 标准化矩阵 Z（向量归一化）")
    z_df = pd.DataFrame(result.standardized_matrix, columns=indicators)
    z_df.insert(0, "姓名", names)
    print(z_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("正理想解 Z+：", np.round(result.best, 4))
    print("负理想解 Z-：", np.round(result.worst, 4))

    print("\n[3] 距离、得分与排名")
    summary = pd.DataFrame(
        {
            "姓名": names,
            "d+": result.d_plus,
            "d-": result.d_minus,
            "未归一化得分": result.score,
            "归一化得分": result.normalized_score,
            "排名": result.rank,
        }
    )
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
