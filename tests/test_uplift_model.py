"""uplift 모델의 핵심 동작을 확인하는 작은 단위 테스트."""

import unittest
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.uplift_model import (
    CausalForestLearner,
    TLearner,
    _rank_order,
    _top_count,
    _qini_evaluation,
    _fitted_model_components,
    build_preprocessing_log,
    compare_candidate_models,
    predict_uplift_from_artifact,
)


class TLearnerTests(unittest.TestCase):
    def test_fits_numeric_and_categorical_features_with_missing_values(self) -> None:
        """범주형·숫자형 변수와 결측이 있어도 두 군의 uplift 점수를 계산한다."""
        rng = np.random.default_rng(42)
        row_count = 240
        features = pd.DataFrame(
            {
                "나이": rng.normal(45, 10, row_count),
                "gender": rng.choice(["F", "M", "U"], row_count),
            }
        )
        features.loc[::13, "나이"] = np.nan
        treatment = np.tile([0, 1], row_count // 2).astype(np.int8)
        target = np.tile([0, 1, 1, 0], row_count // 4).astype(np.int8)

        learner = TLearner().fit(
            features,
            treatment,
            target,
            LogisticRegression(max_iter=300),
        )

        new_features = features.iloc[:12].copy()
        new_features.loc[new_features.index[0], "gender"] = "new-category"
        scores = learner.predict_uplift(new_features)

        self.assertEqual(len(scores), len(new_features))
        self.assertTrue(np.isfinite(scores).all())

        preprocessing_log = build_preprocessing_log(
            features,
            features,
            treatment,
            learner,
            "logistic_regression",
        )
        age_log = preprocessing_log[preprocessing_log["feature"] == "나이"]
        gender_log = preprocessing_log[preprocessing_log["feature"] == "gender"]
        self.assertEqual(len(age_log), 2)
        self.assertTrue(age_log["missing_indicator_added"].all())
        self.assertTrue((age_log["imputation_method"] == "median").all())
        self.assertTrue((age_log["scaling"] == "StandardScaler").all())
        self.assertTrue(age_log["outlier_handling"].str.contains("IQR").all())
        self.assertTrue((gender_log["imputation_value"] == "__missing__").all())
        self.assertTrue(
            gender_log["encoding"].str.startswith("OneHotEncoder").all()
        )

        # 저장 파일은 사용자 정의 클래스가 아니라 두 개의 sklearn 모델과 입력 열을 담는다.
        artifact = {
            "treatment_models": learner.models_,
            "feature_columns": learner.feature_columns_,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = f"{temporary_directory}/uplift_model.joblib"
            joblib.dump(artifact, model_path)
            loaded_artifact = joblib.load(model_path)
            loaded_scores = predict_uplift_from_artifact(
                loaded_artifact,
                new_features,
            )

        np.testing.assert_allclose(scores, loaded_scores)

    def test_top_count_uses_ceiling_for_a_fixed_send_fraction(self) -> None:
        """발송 비율이 정수 고객 수로 나누어지지 않아도 최소 인원을 올림한다."""
        self.assertEqual(_top_count(11, 0.2), 3)
        self.assertEqual(_top_count(11, 1.0), 11)

    def test_ranking_breaks_ties_reproducibly(self) -> None:
        """동점 점수는 시드를 고정하면 재현 가능한 순서로 정렬된다."""
        scores = np.array([0.2, 0.2, 0.1, 0.3])
        first = _rank_order(scores, np.random.default_rng(7))
        second = _rank_order(scores, np.random.default_rng(7))

        np.testing.assert_array_equal(first, second)
        self.assertEqual(first[0], 3)

    def test_qini_coefficient_rewards_a_better_uplift_ranking(self) -> None:
        """실제 발송 효과에 맞는 순위는 무작위보다 높은 Qini를 갖는다."""
        treatment = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.int8)
        target = np.array([1, 0, 1, 0, 0, 1, 0, 1], dtype=np.int8)
        scores = np.array([4, 3, 2, 1, -1, -2, -3, -4], dtype=float)

        curve, metrics = _qini_evaluation(
            target,
            treatment,
            {"good_ranking": scores, "bad_ranking": -scores},
        )
        coefficients = metrics.set_index("method")["qini_coefficient"]
        perfect_curve_end = curve.loc[
            (curve["method"] == "good_ranking")
            & np.isclose(curve["send_share"], 1.0),
            "cumulative_incremental_responses",
        ].iloc[0]

        self.assertGreater(coefficients["good_ranking"], 0)
        self.assertLess(coefficients["bad_ranking"], 0)
        self.assertEqual(coefficients["random_baseline"], 0)
        self.assertEqual(perfect_curve_end, 0)

    def test_candidate_comparison_fits_all_five_model_families(self) -> None:
        """내부 검증이 T-learner 후보 4종과 Causal Forest를 모두 평가한다."""
        rng = np.random.default_rng(202)
        row_count = 800
        treatment = rng.integers(0, 2, size=row_count, dtype=np.int8)
        age = rng.normal(45, 12, size=row_count)
        purchase_probability = 1 / (
            1 + np.exp(-(-0.3 + 0.02 * (age - 45) + 0.25 * treatment))
        )
        target = rng.binomial(1, purchase_probability).astype(np.int8)
        features = pd.DataFrame(
            {
                "나이": age,
                "gender": rng.choice(["F", "M", "U"], size=row_count),
            }
        )

        report, selected_model = compare_candidate_models(
            features,
            treatment,
            target,
        )

        self.assertEqual(
            set(report["model"]),
            {
                "logistic_regression",
                "hist_gradient_boosting",
                "random_forest",
                "lightgbm",
                "causal_forest",
            },
        )
        self.assertIn(selected_model, set(report["model"]))
        self.assertTrue(np.isfinite(report["mean_uplift_for_selection"]).all())

    def test_causal_forest_artifact_preserves_uplift_predictions(self) -> None:
        """Causal Forest 직렬화 전후 고객별 처리 효과 점수가 같다."""
        rng = np.random.default_rng(88)
        row_count = 400
        treatment = rng.integers(0, 2, size=row_count, dtype=np.int8)
        feature = rng.normal(size=row_count)
        probability = 1 / (
            1 + np.exp(-(-0.2 + 0.3 * feature + treatment * (0.15 + 0.4 * feature)))
        )
        target = rng.binomial(1, probability).astype(np.int8)
        features = pd.DataFrame(
            {
                "feature": feature,
                "category": rng.choice(["a", "b"], size=row_count),
            }
        )
        learner = CausalForestLearner().fit(features, treatment, target)
        new_features = features.iloc[:20]
        preprocessing_log = build_preprocessing_log(
            features,
            features,
            treatment,
            learner,
            "causal_forest",
        )
        artifact = {
            **_fitted_model_components(learner),
            "feature_columns": list(features.columns),
        }

        self.assertEqual(preprocessing_log["treatment_flg"].unique().tolist(), ["all"])
        self.assertTrue(
            preprocessing_log["actions"]
            .str.contains("학습 데이터 전체 중앙값")
            .any()
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = f"{temporary_directory}/causal_forest.joblib"
            joblib.dump(artifact, model_path)
            loaded_artifact = joblib.load(model_path)
            loaded_scores = predict_uplift_from_artifact(
                loaded_artifact,
                new_features,
            )

        np.testing.assert_allclose(
            learner.predict_uplift(new_features),
            loaded_scores,
        )


if __name__ == "__main__":
    unittest.main()
