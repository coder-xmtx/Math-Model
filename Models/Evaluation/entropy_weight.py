"""熵权法：根据指标在样本之间的离散程度计算客观权重。

输入矩阵应已完成正向化（所有指标均为极大型）。若存在负数，会先按列做
极差标准化映射到 [0, 1]；若全为非负数，则直接使用（正数列的缩放不影响
概率 p_ij 与最终权重）。

约定：
- 0 * ln(0) = 0；
- 若某指标在所有样本上取值相同（无区分度），则 e_j = 1、o_j = 0、W_j = 0；
- 若所有指标都无区分度，则无法计算熵权，抛出 ValueError。

运行示例：
    uv run python "Models/Evaluation/entropy_weight.py"
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from indicators import minmax_normalize


@dataclass(frozen=True)
class EntropyWeightResult:
    """熵权法计算结果。"""

    normalized_matrix: NDArray[np.float64]  # 用于计算概率的非负矩阵
    probability_matrix: NDArray[np.float64]  # 概率矩阵 P
    entropy: NDArray[np.float64]  # 信息熵 e_j
    divergence: NDArray[np.float64]  # 信息效用值 o_j = 1 - e_j
    weights: NDArray[np.float64]  # 熵权 W_j


def entropy_weight(X: ArrayLike, *, normalize: str = "auto") -> EntropyWeightResult:
    """计算熵权。

    参数
    ----
    X:
        形状为 (n 个样本, m 个指标) 的决策矩阵，需已正向化，且 n >= 2。
    normalize:
        - ``"auto"``（默认）：存在负数时按列做极差标准化；
        - ``"minmax"``：总是按列做极差标准化。
    """
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("X 必须是二维矩阵（行=样本，列=指标）")
    n, m = matrix.shape
    if n < 2:
        raise ValueError("熵权法至少需要 2 个样本（n >= 2）")
    if m < 1:
        raise ValueError("X 至少需要 1 个指标")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("X 中包含 NaN 或无穷大")
    if normalize not in {"auto", "minmax"}:
        raise ValueError("normalize 只能取 'auto' 或 'minmax'")

    # 1. 非负化：存在负数时用极差标准化；全非负时直接使用
    if normalize == "minmax" or (normalize == "auto" and np.any(matrix < 0)):
        work = minmax_normalize(matrix)
    else:
        work = matrix.copy()

    # 2. 概率矩阵 P（每列归一化；全为 0 的列后续单独处理）
    constant = np.ptp(matrix, axis=0) == 0
    column_sums = work.sum(axis=0)

    probability = np.zeros_like(work)
    for j in range(m):
        if column_sums[j] > 0:
            probability[:, j] = work[:, j] / column_sums[j]

    # 3. 信息熵 e_j（约定 0 ln 0 = 0）
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(probability > 0, probability * np.log(probability), 0.0)
    entropy = -terms.sum(axis=0) / np.log(n)
    entropy = np.clip(entropy, 0.0, 1.0)
    entropy[constant] = 1.0  # 所有样本相同 -> 完全没有区分信息

    # 4. 信息效用值 o_j = 1 - e_j
    divergence = 1.0 - entropy
    divergence[np.isclose(divergence, 0.0, atol=1e-12)] = 0.0

    # 5. 归一化得到权重
    total = divergence.sum()
    if total <= 0:
        raise ValueError(
            "所有指标在各样本间取值都相同，无法计算熵权；请删除无区分度的指标或改用等权/主观赋权"
        )
    weights = divergence / total

    return EntropyWeightResult(
        normalized_matrix=work,
        probability_matrix=probability,
        entropy=entropy,
        divergence=divergence,
        weights=weights,
    )


def main() -> None:
    names = ["甲", "乙", "丙", "丁"]
    indicators = ["高代成绩", "竞赛得分", "科研表现", "实践表现"]
    # 四项均为极大型指标，数值已为正数
    X = np.array(
        [
            [80, 70, 60, 90],
            [90, 85, 80, 75],
            [89, 80, 82, 88],
            [70, 60, 75, 65],
        ],
        dtype=float,
    )

    result = entropy_weight(X)

    print("=" * 72)
    print("熵权法示例：四位同学的四项指标")
    print("=" * 72)

    print("\n[1] 概率矩阵 P")
    p_df = pd.DataFrame(result.probability_matrix, columns=indicators)
    p_df.insert(0, "学生", names)
    print(p_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n[2] 信息熵、信息效用值与熵权")
    summary = pd.DataFrame(
        {
            "指标": indicators,
            "信息熵 e_j": result.entropy,
            "信息效用值 o_j = 1 - e_j": result.divergence,
            "熵权 W_j": result.weights,
        }
    )
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("权重之和：", f"{result.weights.sum():.4f}")

    # 一个反例：在 TOPSIS 例题的数据上单独使用熵权法，
    # “违纪次数”会得到约 99.5% 的权重，说明熵权法不能盲目使用。
    X_topsis_example = np.array(
        [
            [80, 90, 0],
            [90, 85, 1],
            [89, 80, 2],
        ],
        dtype=float,
    )
    warning_result = entropy_weight(X_topsis_example)
    print("\n[提醒] 对 TOPSIS 例题三列数据单独使用熵权法：")
    print(
        "权重 =",
        np.round(warning_result.weights, 4),
        "（违纪次数权重约 99.5%，显然需要结合主观判断/组合赋权）",
    )


if __name__ == "__main__":
    main()
