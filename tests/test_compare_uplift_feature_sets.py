import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.compare_uplift_feature_sets import SIGNIFICANT_FEATURES, run_comparison


class CompareUpliftFeatureSetsTests(unittest.TestCase):
    def test_uses_full_feature_validation_winner_for_both_feature_sets(self) -> None:
        feature_columns = sorted(SIGNIFICANT_FEATURES) + [
            f"extra_{index}" for index in range(11)
        ]
        train = pd.DataFrame({"client_id": range(4)})
        features = pd.DataFrame(
            {column: np.arange(4, dtype=float) for column in feature_columns}
        )
        treatment = np.array([0, 1, 0, 1])
        target = np.array([0, 1, 1, 0])
        validation_reports = {
            18: pd.DataFrame(
                {
                    "model": ["causal_forest", "logistic_regression"],
                    "mean_uplift_for_selection": [0.09, 0.08],
                }
            ),
            7: pd.DataFrame(
                {
                    "model": ["logistic_regression", "causal_forest"],
                    "mean_uplift_for_selection": [0.10, 0.07],
                }
            ),
        }
        policy_report = pd.DataFrame(
            {
                "method": ["uplift_model", "uplift_model"],
                "send_share": [0.10, 0.20],
                "uplift_pp": [4.0, 5.0],
                "uplift_ci_lower_pp": [2.0, 3.0],
                "uplift_ci_upper_pp": [6.0, 7.0],
                "incremental_purchases_gain_vs_random": [8.0, 10.0],
                "incremental_purchases_gain_ci_lower": [4.0, 5.0],
                "incremental_purchases_gain_ci_upper": [12.0, 15.0],
            }
        )
        qini_metrics = pd.DataFrame(
            {
                "method": ["uplift_model"],
                "auuc": [100.0],
                "qini_coefficient": [20.0],
            }
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with (
                patch(
                    "src.compare_uplift_feature_sets.load_training_data",
                    return_value=(train, features, treatment, target, feature_columns),
                ),
                patch(
                    "src.compare_uplift_feature_sets.compare_candidate_models",
                    side_effect=lambda subset, *_: (
                        validation_reports[len(subset.columns)].copy(),
                        str(
                            validation_reports[len(subset.columns)].iloc[0]["model"]
                        ),
                    ),
                ),
                patch(
                    "src.compare_uplift_feature_sets.fit_selected_model",
                    return_value=object(),
                ) as fit_model,
                patch(
                    "src.compare_uplift_feature_sets.build_preprocessing_log",
                    return_value=pd.DataFrame({"feature": ["placeholder"]}),
                ),
                patch(
                    "src.compare_uplift_feature_sets.evaluate_test_data",
                    return_value=(
                        policy_report,
                        pd.DataFrame(),
                        pd.DataFrame(),
                        qini_metrics,
                    ),
                ),
                patch(
                    "src.compare_uplift_feature_sets._fitted_model_components",
                    return_value={},
                ),
                patch("src.compare_uplift_feature_sets.joblib.dump"),
                patch("src.compare_uplift_feature_sets._plot_comparison"),
            ):
                summary = run_comparison(
                    output_dir=root / "results",
                    figure_path=root / "comparison.png",
                )

        self.assertEqual(
            [call.args[3] for call in fit_model.call_args_list],
            ["causal_forest", "causal_forest"],
        )
        self.assertEqual(summary["selected_model"].tolist(), [
            "causal_forest",
            "causal_forest",
        ])
        self.assertAlmostEqual(summary.loc[0, "validation_mean_uplift_pp"], 9.0)
        self.assertAlmostEqual(summary.loc[1, "validation_mean_uplift_pp"], 7.0)
        self.assertAlmostEqual(summary.loc[0, "test_uplift_top_10_pp"], 4.0)
        self.assertAlmostEqual(summary.loc[0, "test_uplift_top_20_pp"], 5.0)
        self.assertAlmostEqual(
            summary.loc[0, "test_uplift_ci_lower_top_10_pp"],
            2.0,
        )
        self.assertAlmostEqual(summary.loc[0, "test_uplift_ci_upper_top_10_pp"], 6.0)
        self.assertAlmostEqual(summary.loc[0, "test_uplift_ci_lower_pp"], 3.0)
        self.assertAlmostEqual(summary.loc[0, "test_uplift_ci_upper_pp"], 7.0)
        self.assertAlmostEqual(
            summary.loc[0, "incremental_purchase_gain_vs_random_top_10"],
            8.0,
        )
        self.assertAlmostEqual(
            summary.loc[0, "incremental_purchase_gain_ci_lower_top_10"],
            4.0,
        )
        self.assertAlmostEqual(
            summary.loc[0, "incremental_purchase_gain_ci_upper_top_10"],
            12.0,
        )
        self.assertAlmostEqual(
            summary.loc[0, "incremental_purchase_gain_vs_random_top_20"],
            10.0,
        )
        self.assertAlmostEqual(
            summary.loc[0, "incremental_purchase_gain_ci_lower"],
            5.0,
        )
        self.assertAlmostEqual(
            summary.loc[0, "incremental_purchase_gain_ci_upper"],
            15.0,
        )


if __name__ == "__main__":
    unittest.main()
