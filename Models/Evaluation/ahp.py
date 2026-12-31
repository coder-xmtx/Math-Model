"""层次分析法 AHP, Analytic Hierarchy Process

提供：
- consistency_test: 一致性检验 lambda_max、CI、RI、CR
- compute_weights: 由判断矩阵计算权重（特征值法 / 算术平均法 / 几何平均法）
- aggregate_scores: 层次总排序（准则权重 × 各准则下方案权重）
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from indicators import rank_descending

# Saaty 平均随机一致性指标 RI（n = 1 ~ 15）
RI_TABLE: dict[int, float] = {
    1: 0.0,
    2: 0.0,
    3: 0.52,
    4: 0.89,
    5: 1.12,
    6: 1.26,
    7: 1.36,
    8: 1.41,
    9: 1.46,
    10: 1.49,
    11: 1.52,
    12: 1.54,
    13: 1.56,
    14: 1.58,
    15: 1.59,
}

CR_THRESHOLD = 0.1
WeightMethod = Literal["eigenvalue", "arithmetic", "geometric"]


@dataclass(frozen=True)
class ConsistencyResult:
    """一致性检验结果。"""

    n: int
    lambda_max: float
    ci: float
    ri: float
    cr: float
    passed: bool


def _validate_judgment_matrix(A: ArrayLike) -> NDArray[np.float64]:
    """检查判断矩阵是否合法：方阵、正数、对角线为 1、正互反。"""
    matrix = np.asarray(A, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("判断矩阵必须是非空方阵")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("判断矩阵中包含 NaN 或无穷大")
    if np.any(matrix <= 0):
        raise ValueError("判断矩阵的元素必须全部为正数")
    if not np.allclose(np.diag(matrix), 1.0):
        raise ValueError("判断矩阵的主对角线元素必须为 1")
    if not np.allclose(matrix * matrix.T, 1.0, rtol=0, atol=1e-3):
        raise ValueError(
            "判断矩阵应满足互反性 a_ij * a_ji = 1；录入倒数时建议直接写 1/3，而不是 0.33"
        )
    return matrix


def _largest_eigenpair(
    matrix: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64]]:
    """求最大特征值及其归一化特征向量。"""
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    index = int(np.argmax(eigenvalues.real))
    lambda_max = float(eigenvalues[index].real)
    vector = np.abs(eigenvectors[:, index].real)
    total = vector.sum()
    if total == 0:
        raise ValueError("无法求得正特征向量")
    return lambda_max, vector / total


def consistency_test(A: ArrayLike) -> ConsistencyResult:
    """对判断矩阵做一致性检验。

    CI = (lambda_max - n) / (n - 1), CR = CI / RI；
    当 CR < 0.1（且 n > 2 时 RI > 0）认为一致性可以接受。
    """
    matrix = _validate_judgment_matrix(A)
    n = matrix.shape[0]
    if n not in RI_TABLE:
        raise ValueError(
            f"RI 表只整理到 n=15，当前阶数为 {n}；"
            "实际应用中判断矩阵阶数一般不超过 9，建议减少同层指标数量或分层处理"
        )

    lambda_max, _ = _largest_eigenpair(matrix)
    ci = max(lambda_max - n, 0.0) / (n - 1) if n > 1 else 0.0
    ri = RI_TABLE[n]
    cr = ci / ri if ri > 0 else 0.0
    return ConsistencyResult(
        n=n,
        lambda_max=lambda_max,
        ci=ci,
        ri=ri,
        cr=cr,
        passed=cr < CR_THRESHOLD,
    )


def compute_weights(
    A: ArrayLike,
    method: WeightMethod = "eigenvalue",
) -> NDArray[np.float64]:
    """由判断矩阵计算权重向量（各分量之和为 1）。

    method:
        - ``"eigenvalue"``：特征值法，取最大特征值对应的归一化特征向量；
        - ``"arithmetic"``：算术平均法，列归一化后按行求平均；
        - ``"geometric"``：几何平均法，按行求几何平均数后归一化。
    """
    matrix = _validate_judgment_matrix(A)
    n = matrix.shape[0]

    if method == "eigenvalue":
        _, weights = _largest_eigenpair(matrix)
        return weights

    if method == "arithmetic":
        column_normalized = matrix / matrix.sum(axis=0)
        weights = column_normalized.mean(axis=1)
        return weights / weights.sum()

    if method == "geometric":
        row_geometric_mean = np.prod(matrix, axis=1) ** (1.0 / n)
        return row_geometric_mean / row_geometric_mean.sum()

    raise ValueError(
        f"未知的权重计算方法：{method!r}，可选 'eigenvalue'、'arithmetic'、'geometric'"
    )


def aggregate_scores(
    criteria_weights: ArrayLike,
    scheme_weights: ArrayLike,
) -> NDArray[np.float64]:
    """层次总排序：计算各方案的综合得分。

    参数
    ----
    criteria_weights:
        长度为 m 的准则层权重。
    scheme_weights:
        形状为 (m, n) 的矩阵，第 j 行为第 j 个准则下 n 个方案的局部权重。

    返回
    ----
    长度为 n 的综合得分向量：s_i = sum_j w_j * s_ij。
    """
    weights = np.asarray(criteria_weights, dtype=float)
    local = np.asarray(scheme_weights, dtype=float)
    if weights.ndim != 1:
        raise ValueError("criteria_weights 必须是一维数组")
    if local.ndim != 2:
        raise ValueError("scheme_weights 必须是二维矩阵（准则数 × 方案数）")
    if local.shape[0] != weights.size:
        raise ValueError(
            f"scheme_weights 的行数应为 {weights.size}（准则数），实际为 {local.shape[0]}"
        )
    return weights @ local


def _print_consistency(name: str, result: ConsistencyResult) -> None:
    status = "通过" if result.passed else "未通过"
    print(
        f"{name:<6} λmax={result.lambda_max:.4f}  "
        f"CI={result.ci:.4f}  RI={result.ri:.2f}  "
        f"CR={result.cr:.4f}  [{status}]"
    )


def main() -> None:
    criteria_names = ["景色", "费用", "居住", "饮食", "交通"]
    scheme_names = ["杭州", "桂林", "张家界"]

    criteria_matrix = np.array(
        [
            [1, 1 / 2, 4, 3, 3],
            [2, 1, 7, 5, 5],
            [1 / 4, 1 / 7, 1, 1 / 2, 1 / 3],
            [1 / 3, 1 / 5, 2, 1, 1],
            [1 / 3, 1 / 5, 3, 1, 1],
        ],
        dtype=float,
    )

    # 各准则下三个旅游地的判断矩阵（教学示例；实际应由决策者给出）
    scheme_matrices: dict[str, NDArray[np.float64]] = {
        "景色": np.array([[1, 3, 4], [1 / 3, 1, 2], [1 / 4, 1 / 2, 1]], dtype=float),
        "费用": np.array([[1, 1 / 2, 1 / 3], [2, 1, 1], [3, 1, 1]], dtype=float),
        "居住": np.array([[1, 2, 4], [1 / 2, 1, 2], [1 / 4, 1 / 2, 1]], dtype=float),
        "饮食": np.array([[1, 2, 3], [1 / 2, 1, 2], [1 / 3, 1 / 2, 1]], dtype=float),
        "交通": np.array([[1, 1, 2], [1, 1, 2], [1 / 2, 1 / 2, 1]], dtype=float),
    }

    print("=" * 72)
    print("AHP 示例：选择旅游目的地（杭州 / 桂林 / 张家界）")
    print("=" * 72)

    criteria_check = consistency_test(criteria_matrix)
    print("\n[1] 一致性检验")
    _print_consistency("准则层", criteria_check)
    for name, matrix in scheme_matrices.items():
        _print_consistency(name, consistency_test(matrix))

    criteria_weights = compute_weights(criteria_matrix, method="eigenvalue")
    print("\n[2] 准则层权重（特征值法）")
    print(
        pd.DataFrame({"准则": criteria_names, "权重": criteria_weights}).to_string(
            index=False, float_format=lambda v: f"{v:.4f}"
        )
    )

    print("\n[3] 三种方法对比（准则层判断矩阵）")
    comparison = pd.DataFrame(
        {
            "准则": criteria_names,
            "特征值法": compute_weights(criteria_matrix, "eigenvalue"),
            "算术平均法": compute_weights(criteria_matrix, "arithmetic"),
            "几何平均法": compute_weights(criteria_matrix, "geometric"),
        }
    )
    print(comparison.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    scheme_rows = []
    local_weight_rows = []
    for name, matrix in scheme_matrices.items():
        local_weights = compute_weights(matrix, method="eigenvalue")
        check = consistency_test(matrix)
        local_weight_rows.append(local_weights)
        scheme_rows.append(
            {
                "准则": name,
                "准则权重": criteria_weights[criteria_names.index(name)],
                **{scheme: local_weights[i] for i, scheme in enumerate(scheme_names)},
                "CR": check.cr,
            }
        )

    local_weight_matrix = np.vstack(local_weight_rows)
    print("\n[4] 各准则下方案的局部权重")
    print(pd.DataFrame(scheme_rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    total_scores = aggregate_scores(criteria_weights, local_weight_matrix)
    print("\n[5] 层次总排序（综合得分）")
    print(
        pd.DataFrame(
            {
                "方案": scheme_names,
                "综合得分": total_scores,
                "排名": rank_descending(total_scores),
            }
        ).to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )


if __name__ == "__main__":
    main()
