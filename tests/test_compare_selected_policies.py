"""두 모델 상위 정책과 무작위 선별 비교 테스트."""

import unittest

import numpy as np
import pandas as pd

from src.compare_selected_policies import (
    build_customer_policy_scores,
    compare_policies,
)


class CompareSelectedPoliciesTests(unittest.TestCase):
    def test_compares_fixed_share_for_both_models_and_random_selection(self) -> None:
        """세 방식 모두 같은 고객 수를 선택하고 무작위 기준 대비 차이를 계산한다."""
        rng = np.random.default_rng(128)
        row_count = 1_000
        treatment = rng.integers(0, 2, size=row_count, dtype=np.int8)
        covariate = rng.normal(size=row_count)
        probability = 1 / (
            1 + np.exp(-(-0.2 + 0.25 * covariate + 0.7 * treatment))
        )
        target = rng.binomial(1, probability).astype(np.int8)
        scores = {
            "t_learner_causal_forest": covariate + rng.normal(0, 0.1, row_count),
            "s_learner_random_forest": -covariate + rng.normal(0, 0.1, row_count),
        }

        report, random_example, ranked_positions_by_model = compare_policies(
            target,
            treatment,
            scores,
            send_share=0.10,
            bootstrap_replicates=40,
            random_selection_draws=100,
            seed=17,
        )

        self.assertEqual(
            set(report["case"]),
            {
                "t_learner_causal_forest",
                "s_learner_random_forest",
                "random_selection",
            },
        )
        self.assertTrue((report["selected_customers"] == 100).all())
        self.assertEqual(len(np.unique(random_example)), 100)
        self.assertEqual(set(ranked_positions_by_model), set(scores))
        self.assertTrue(
            (
                report.loc[report["case"] != "random_selection", "uplift_pp"]
                .notna()
            ).all()
        )

        customer_scores = build_customer_policy_scores(
            pd.Series([f"client-{index}" for index in range(row_count)]),
            scores,
            selected_count=100,
            random_example=random_example,
            ranked_positions_by_model=ranked_positions_by_model,
        )
        self.assertEqual(int(customer_scores["random_selection_example"].sum()), 100)
        self.assertTrue((customer_scores["t_learner_causal_forest_selected"].sum() == 100))
        self.assertTrue((customer_scores["s_learner_random_forest_selected"].sum() == 100))
        for case_name, ranked_positions in ranked_positions_by_model.items():
            selected_customer_ids = set(
                customer_scores.loc[
                    customer_scores[f"{case_name}_selected"], "client_id"
                ]
            )
            expected_customer_ids = {
                f"client-{index}" for index in ranked_positions[:100]
            }
            self.assertEqual(selected_customer_ids, expected_customer_ids)


if __name__ == "__main__":
    unittest.main()
