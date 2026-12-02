"""S-learner Random Forest 고객 점수화 프로그램 테스트."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from src.score_s_learner import run, score_customers


def _artifact() -> dict[str, object]:
    return {
        "model_type": "s_learner",
        "model_name": "random_forest",
        "feature_columns": ["feature"],
        "model": "test-pipeline",
    }


class ScoreSLearnerTests(unittest.TestCase):
    def test_selects_top_uplift_customers_and_returns_ranked_scores(self) -> None:
        customers = pd.DataFrame(
            {
                "client_id": ["c1", "c2", "c3", "c4"],
                "feature": [1.0, 2.0, 3.0, 4.0],
                "treatment_flg": [0, 1, 0, 1],
                "target": [0, 1, 0, 1],
            }
        )

        with patch(
            "src.score_s_learner._predict_uplift",
            return_value=np.array([0.1, -0.2, 0.4, 0.4]),
        ):
            result = score_customers(customers, _artifact(), send_fraction=0.5)

        self.assertEqual(set(result["client_id"].tolist()[:2]), {"c3", "c4"})
        self.assertEqual(int(result["send_recommended"].sum()), 2)
        self.assertEqual(result["rank"].tolist(), [1, 2, 3, 4])
        self.assertAlmostEqual(result.iloc[0]["predicted_uplift_pp"], 40.0)
        self.assertNotIn("target", result.columns)
        self.assertNotIn("treatment_flg", result.columns)

    def test_rejects_non_random_forest_artifact(self) -> None:
        artifact = _artifact()
        artifact["model_name"] = "lightgbm"
        customers = pd.DataFrame({"client_id": ["c1"], "feature": [1.0]})

        with self.assertRaisesRegex(ValueError, "Random Forest"):
            score_customers(customers, artifact, send_fraction=1.0)

    def test_rejects_missing_features_and_invalid_send_fraction(self) -> None:
        customers = pd.DataFrame({"client_id": ["c1"]})
        with self.assertRaisesRegex(ValueError, "특성 열"):
            score_customers(customers, _artifact(), send_fraction=1.0)
        with self.assertRaisesRegex(ValueError, "발송 비율"):
            score_customers(
                pd.DataFrame({"client_id": ["c1"], "feature": [1.0]}),
                _artifact(),
                send_fraction=0,
            )

    def test_run_writes_csv_from_input_and_saved_model(self) -> None:
        customers = pd.DataFrame(
            {
                "client_id": ["c1", "c2", "c3", "c4"],
                "feature": [1.0, 2.0, 3.0, 4.0],
            }
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "customers.csv"
            model_path = root / "model.joblib"
            output_path = root / "results" / "recommendations.csv"
            customers.to_csv(input_path, index=False)
            joblib.dump(_artifact(), model_path)

            with patch(
                "src.score_s_learner._predict_uplift",
                return_value=np.array([0.1, -0.2, 0.4, 0.0]),
            ):
                result = run(
                    input_path=input_path,
                    model_path=model_path,
                    output_path=output_path,
                    send_fraction=0.25,
                )

            saved = pd.read_csv(output_path)

        self.assertEqual(len(result), 4)
        self.assertEqual(saved["client_id"].tolist()[0], "c3")
        self.assertEqual(int(saved["send_recommended"].sum()), 1)


if __name__ == "__main__":
    unittest.main()
