"""组合评价案例：AHP（主观权重）+ 熵权法（客观权重）+ TOPSIS（排序）。

数据：四位同学在四项极大型指标上的得分（见 ``EntropyWeight.md`` 与
``Combined.md``）。

运行示例：
    uv run python "Models/Evaluation/combined.py"
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ahp import compute_weights, consistency_test
from entropy_weight import entropy_weight
from topsis import topsis


def main() -> None:
    names = ["甲", "乙", "丙", "丁"]
    indicators = ["高代成绩", "竞赛得分", "科研表现", "实践表现"]
    X = np.array(
        [
            [80, 70, 60, 90],
            [90, 85, 80, 75],
            [89, 80, 82, 88],
            [70, 60, 75, 65],
        ],
        dtype=float,
    )

    # 1. AHP 主观权重：四位评委/决策者给出的 4 阶判断矩阵（教学示例）
    judgment = np.array(
        [
            [1, 2, 3, 4],
            [1 / 2, 1, 2, 3],
            [1 / 3, 1 / 2, 1, 2],
            [1 / 4, 1 / 3, 1 / 2, 1],
        ],
        dtype=float,
    )
    check = consistency_test(judgment)
    w_ahp = compute_weights(judgment, method="eigenvalue")

    # 2. 熵权法客观权重
    entropy_result = entropy_weight(X)
    w_entropy = entropy_result.weights

    # 3. 线性组合赋权：w = alpha * w_AHP + (1 - alpha) * w_entropy
    alpha = 0.5
    combined_weights = alpha * w_ahp + (1.0 - alpha) * w_entropy

    # 4. 加权 TOPSIS（四项均为极大型指标，无需正向化）
    result = topsis(X, weights=combined_weights)

    print("=" * 72)
    print("组合评价示例：AHP + 熵权法 + TOPSIS")
    print("=" * 72)

    print("\n[1] AHP 判断矩阵一致性检验")
    print(
        f"lambda_max={check.lambda_max:.4f}  CI={check.ci:.4f}  "
        f"RI={check.ri:.2f}  CR={check.cr:.4f}  "
        f"[{'通过' if check.passed else '未通过'}]"
    )

    print("\n[2] 三种权重对比")
    weight_table = pd.DataFrame(
        {
            "指标": indicators,
            "AHP主观权重": w_ahp,
            "熵权法客观权重": w_entropy,
            "组合权重(alpha=0.5)": combined_weights,
        }
    )
    print(weight_table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n[3] 组合权重下的 TOPSIS 结果")
    result_table = pd.DataFrame(
        {
            "学生": names,
            "d+": result.d_plus,
            "d-": result.d_minus,
            "得分": result.score,
            "归一化得分": result.normalized_score,
            "排名": result.rank,
        }
    )
    print(result_table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n[4] 权重系数 alpha 的敏感性分析（alpha=1 仅 AHP，alpha=0 仅熵权法）")
    sensitivity_rows = []
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        weights = a * w_ahp + (1.0 - a) * w_entropy
        current = topsis(X, weights=weights)
        ranking = " > ".join(names[i] for i in np.argsort(-current.score, kind="stable"))
        sensitivity_rows.append(
            {
                "alpha": a,
                **{name: current.score[i] for i, name in enumerate(names)},
                "排序": ranking,
            }
        )
    print(pd.DataFrame(sensitivity_rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
