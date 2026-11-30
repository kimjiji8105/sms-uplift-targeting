"""S-learner 핵심 동작을 확인하는 단위 테스트."""

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from src.s_learner import (
    SLearner,
    build_preprocessing_log,
    predict_uplift_from_artifact,
)
from src.uplift_model import TREATMENT_COLUMN


class SLearnerTests(unittest.TestCase):
    def test_treatment_is_used_as_a_feature_for_counterfactual_predictions(self) -> None:
        """한 분류기의 발송·미발송 입력 차이가 uplift 점수가 된다."""
        rng = np.random.default_rng(38)
        row_count = 800
        treatment = rng.integers(0, 2, size=row_count, dtype=np.int8)
        age = rng.normal(45, 10, size=row_count)
        probability = expit(-0.4 + 0.02 * (age - 45) + 0.9 * treatment)
        target = rng.binomial(1, probability).astype(np.int8)
        features = pd.DataFrame(
            {
                "나이": age,
                "gender": rng.choice(["F", "M", "U"], size=row_count),
            }
        )
        features.loc[::29, "나이"] = np.nan

        model = SLearner().fit(
            features,
            treatment,
            target,
            LogisticRegression(max_iter=500),
        )
        if model.model_ is None:
            self.fail("S-learner fit did not create its pipeline.")
        scores = model.predict_uplift(features.iloc[:40])

        numeric_columns = model.model_.named_steps["preprocess"].transformers_[0][2]
        self.assertIn(TREATMENT_COLUMN, numeric_columns)
        self.assertEqual(len(scores), 40)
        self.assertTrue(np.isfinite(scores).all())
        self.assertGreater(float(scores.mean()), 0)

    def test_s_learner_preprocessing_log_and_artifact_round_trip(self) -> None:
        """전처리 로그에 발송 변수가 포함되고 저장 후 점수가 보존된다."""
        rng = np.random.default_rng(91)
        row_count = 500
        treatment = rng.integers(0, 2, size=row_count, dtype=np.int8)
        x = rng.normal(size=row_count)
        target = rng.binomial(1, expit(-0.2 + 0.25 * x + 0.6 * treatment)).astype(
            np.int8
        )
        features = pd.DataFrame(
            {
                "나이": x + 45,
                "category": rng.choice(["a", "b"], size=row_count),
            }
        )
        features.loc[::31, "나이"] = np.nan
        raw_train = features.copy()
        raw_train[TREATMENT_COLUMN] = treatment
        raw_train["target"] = target
        raw_train["client_id"] = np.arange(row_count)

        model = SLearner().fit(
            features,
            treatment,
            target,
            LogisticRegression(max_iter=500),
        )
        if model.model_ is None:
            self.fail("S-learner fit did not create its pipeline.")
        log = build_preprocessing_log(
            raw_train,
            features,
            treatment,
            model,
            "logistic_regression",
        )
        treatment_log = log[log["feature"] == TREATMENT_COLUMN]
        self.assertEqual(len(treatment_log), 1)
        self.assertEqual(treatment_log.iloc[0]["treatment_flg"], "all")

        artifact = {
            "model_type": "s_learner",
            "model": model.model_,
            "feature_columns": model.feature_columns_,
        }
        new_features = features.iloc[:25].copy()
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "s_learner_model.joblib"
            joblib.dump(artifact, path)
            loaded_artifact = joblib.load(path)
            loaded_scores = predict_uplift_from_artifact(
                loaded_artifact,
                new_features,
            )

        np.testing.assert_allclose(
            model.predict_uplift(new_features),
            loaded_scores,
        )

    def test_artifact_prediction_rejects_another_model_type(self) -> None:
        """다른 모델 형식의 아티팩트를 S-learner로 오인하지 않는다."""
        with self.assertRaisesRegex(ValueError, "S-learner"):
            predict_uplift_from_artifact({"model_type": "t_learner"}, pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
