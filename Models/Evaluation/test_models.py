"""评价类模型代码的自检测试（使用标准库 unittest，无需额外依赖）。

运行：
    uv run python "Models/Evaluation/test_models.py"

测试中的期望值与各篇文档中的例题结果对应。
"""

from __future__ import annotations

import unittest

import numpy as np
from numpy.testing import assert_allclose

from ahp import aggregate_scores, compute_weights, consistency_test
from entropy_weight import entropy_weight
from indicators import (
    minmax_normalize,
    positive_transform,
    rank_descending,
    vector_normalize,
)
from topsis import topsis


class TestIndicators(unittest.TestCase):
    def test_cost_transform(self) -> None:
        assert_allclose(positive_transform([2, 1, 0], "cost"), [0, 1, 2])

    def test_target_transform(self) -> None:
        result = positive_transform([6, 7, 8, 9], "target", best=7)
        assert_allclose(result, [0.5, 1.0, 0.5, 0.0])

    def test_interval_transform(self) -> None:
        result = positive_transform([35.2, 35.8, 36.6, 37.1, 38.4], "interval", interval=(36, 37))
        assert_allclose(result, [0.428571, 0.857143, 1.0, 0.928571, 0.0], atol=1e-5)

    def test_interval_all_inside(self) -> None:
        assert_allclose(
            positive_transform([36.2, 36.5, 36.8], "interval", interval=(36, 37)),
            [1.0, 1.0, 1.0],
        )

    def test_normalizers(self) -> None:
        matrix = np.array([[3.0, 1.0], [4.0, 2.0]])
        assert_allclose(vector_normalize(matrix)[:, 0], [0.6, 0.8])
        assert_allclose(minmax_normalize(matrix), [[0.0, 0.0], [1.0, 1.0]])

    def test_rank(self) -> None:
        assert_allclose(rank_descending([0.9, 0.9, 0.5]), [1, 1, 3])


class TestAHP(unittest.TestCase):
    def setUp(self) -> None:
        self.criteria = np.array(
            [
                [1, 1 / 2, 4, 3, 3],
                [2, 1, 7, 5, 5],
                [1 / 4, 1 / 7, 1, 1 / 2, 1 / 3],
                [1 / 3, 1 / 5, 2, 1, 1],
                [1 / 3, 1 / 5, 3, 1, 1],
            ],
            dtype=float,
        )
        self.scenery = np.array([[1, 3, 4], [1 / 3, 1, 2], [1 / 4, 1 / 2, 1]], dtype=float)

    def test_criteria_consistency(self) -> None:
        result = consistency_test(self.criteria)
        assert_allclose(result.lambda_max, 5.072084, atol=1e-5)
        assert_allclose(result.ci, 0.018021, atol=1e-5)
        assert_allclose(result.cr, 0.016090, atol=1e-5)
        self.assertTrue(result.passed)

    def test_criteria_weights(self) -> None:
        weights = compute_weights(self.criteria, "eigenvalue")
        assert_allclose(
            weights,
            [0.2636, 0.4758, 0.0538, 0.0981, 0.1087],
            atol=1e-4,
        )
        arithmetic = compute_weights(self.criteria, "arithmetic")
        assert_allclose(
            arithmetic,
            [0.2623, 0.4744, 0.0545, 0.0985, 0.1103],
            atol=1e-4,
        )

    def test_scenery_weights(self) -> None:
        self.assertTrue(consistency_test(self.scenery).passed)
        assert_allclose(
            compute_weights(self.scenery, "eigenvalue"),
            [0.6250, 0.2385, 0.1365],
            atol=1e-4,
        )
        assert_allclose(
            compute_weights(self.scenery, "arithmetic"),
            [0.6232, 0.2395, 0.1373],
            atol=1e-4,
        )

    def test_total_ranking(self) -> None:
        scheme_matrices = [
            self.scenery,
            np.array([[1, 1 / 2, 1 / 3], [2, 1, 1], [3, 1, 1]], dtype=float),
            np.array([[1, 2, 4], [1 / 2, 1, 2], [1 / 4, 1 / 2, 1]], dtype=float),
            np.array([[1, 2, 3], [1 / 2, 1, 2], [1 / 3, 1 / 2, 1]], dtype=float),
            np.array([[1, 1, 2], [1, 1, 2], [1 / 2, 1 / 2, 1]], dtype=float),
        ]
        criteria_weights = compute_weights(self.criteria, "eigenvalue")
        local = np.vstack([compute_weights(matrix, "eigenvalue") for matrix in scheme_matrices])
        scores = aggregate_scores(criteria_weights, local)
        assert_allclose(scores, [0.3724, 0.3352, 0.2924], atol=1e-4)
        assert_allclose(rank_descending(scores), [1, 2, 3])

    def test_inconsistent_matrix_rejected(self) -> None:
        with self.assertRaises(ValueError):
            consistency_test(np.array([[1, 2], [3, 1]], dtype=float))


class TestTOPSIS(unittest.TestCase):
    def test_documented_example(self) -> None:
        X = np.array([[80, 90, 2], [90, 85, 1], [89, 80, 0]], dtype=float)
        result = topsis(X, kinds=["benefit", "benefit", "cost"])
        assert_allclose(result.d_plus, [0.8969, 0.4485, 0.0682], atol=1e-4)
        assert_allclose(result.d_minus, [0.0678, 0.4534, 0.8964], atol=1e-4)
        assert_allclose(result.score, [0.0703, 0.5027, 0.9293], atol=1e-4)
        assert_allclose(result.normalized_score, [0.0468, 0.3346, 0.6186], atol=1e-4)
        assert_allclose(result.rank, [3, 2, 1])

    def test_weight_does_not_change_rank_for_equal_weights(self) -> None:
        X = np.array([[80, 90, 2], [90, 85, 1], [89, 80, 0]], dtype=float)
        unweighted = topsis(X, kinds=["benefit", "benefit", "cost"])
        equal = topsis(
            X,
            kinds=["benefit", "benefit", "cost"],
            weights=[1 / 3, 1 / 3, 1 / 3],
        )
        assert_allclose(unweighted.score, equal.score, atol=1e-12)


class TestEntropy(unittest.TestCase):
    def test_documented_example(self) -> None:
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
        assert_allclose(
            result.entropy,
            [0.9965, 0.9938, 0.9950, 0.9940],
            atol=1e-4,
        )
        assert_allclose(
            result.weights,
            [0.1704, 0.2988, 0.2424, 0.2884],
            atol=1e-4,
        )
        assert_allclose(result.weights.sum(), 1.0)

    def test_extreme_weight_warning_example(self) -> None:
        # 已正向化的 TOPSIS 例题数据：违纪次数权重约 99.5%
        X = np.array([[80, 90, 0], [90, 85, 1], [89, 80, 2]], dtype=float)
        result = entropy_weight(X)
        assert_allclose(result.weights, [0.0030, 0.0025, 0.9946], atol=1e-4)

    def test_constant_indicator_gets_zero_weight(self) -> None:
        X = np.array([[1, 5], [2, 5], [3, 5]], dtype=float)
        result = entropy_weight(X)
        assert_allclose(result.weights[1], 0.0, atol=1e-12)
        assert_allclose(result.weights.sum(), 1.0)

    def test_all_constant_raises(self) -> None:
        with self.assertRaises(ValueError):
            entropy_weight(np.ones((3, 2)))


class TestCombined(unittest.TestCase):
    def test_combined_example(self) -> None:
        X = np.array(
            [
                [80, 70, 60, 90],
                [90, 85, 80, 75],
                [89, 80, 82, 88],
                [70, 60, 75, 65],
            ],
            dtype=float,
        )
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
        self.assertTrue(check.passed)
        assert_allclose(check.cr, 0.0116, atol=1e-4)
        w_ahp = compute_weights(judgment)
        assert_allclose(w_ahp, [0.4673, 0.2772, 0.1601, 0.0954], atol=1e-4)
        w_entropy = entropy_weight(X).weights
        weights = 0.5 * w_ahp + 0.5 * w_entropy
        assert_allclose(weights, [0.3188, 0.2880, 0.2013, 0.1919], atol=1e-4)
        result = topsis(X, weights=weights)
        assert_allclose(result.score, [0.4788, 0.7597, 0.8742, 0.2517], atol=1e-4)
        assert_allclose(result.rank, [3, 2, 1, 4])


if __name__ == "__main__":
    unittest.main(verbosity=2)
