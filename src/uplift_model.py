"""문자 발송 uplift 모델 학습 및 평가.

실행 예:
    python -m src.uplift_model
    python -m src.uplift_model --send-fraction 0.2
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from econml.grf import CausalForest
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "processed" / "train_v1.parquet"
TEST_PATH = ROOT / "data" / "processed" / "test_v1.parquet"
OUTPUT_DIR = ROOT / "data" / "processed"

ID_COLUMN = "client_id"
TREATMENT_COLUMN = "treatment_flg"
TARGET_COLUMN = "target"
EXCLUDED_FEATURES = {ID_COLUMN, TREATMENT_COLUMN, TARGET_COLUMN}

SEED = 42
VALIDATION_SIZE = 0.25
EVALUATION_SHARES = (0.10, 0.20, 0.30, 0.50, 1.00)
MODEL_SELECTION_SHARES = (0.10, 0.20, 0.30, 0.50)


def _validate_binary_column(values: pd.Series, column_name: str) -> np.ndarray:
    """발송 여부와 구매 여부가 결측 없는 0/1 값인지 확인한다."""
    if values.isna().any():
        raise ValueError(f"{column_name} 열에 결측값이 있습니다.")

    observed = set(values.unique())
    if not observed.issubset({0, 1}):
        raise ValueError(
            f"{column_name} 열은 0과 1만 포함해야 합니다. 확인된 값: {observed}"
        )

    return values.to_numpy(dtype=np.int8)


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    """ID·발송 여부·결과를 제외한 고객 특성 열을 반환한다."""
    missing = EXCLUDED_FEATURES.difference(frame.columns)
    if missing:
        raise ValueError(f"필수 열이 없습니다: {sorted(missing)}")

    columns = [column for column in frame.columns if column not in EXCLUDED_FEATURES]
    if not columns:
        raise ValueError("모델에 사용할 고객 특성 열이 없습니다.")
    return columns


def _prepare_features(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """모델 입력을 구성하고 무한대 값은 결측 처리 파이프라인으로 보낸다."""
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"평가 데이터에 학습 특성 열이 없습니다: {sorted(missing)}")

    features = frame.loc[:, columns].copy()
    numeric_columns = features.select_dtypes(include=["number"]).columns
    features.loc[:, numeric_columns] = features.loc[:, numeric_columns].replace(
        [np.inf, -np.inf], np.nan
    )
    return features


def _make_preprocessor(features: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    """숫자형·범주형 변수의 전처리를 학습 데이터 안에서 구성한다."""
    numeric_columns = features.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [
        column for column in features.columns if column not in numeric_columns
    ]

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_columns:
        numeric_steps: list[tuple[str, Any]] = [
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                    keep_empty_features=True,
                ),
            )
        ]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(
            ("numeric", Pipeline(numeric_steps), numeric_columns)
        )

    if categorical_columns:
        categorical_pipeline = Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value="__missing__",
                        keep_empty_features=True,
                    ),
                ),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
    )


class TLearner:
    """발송군·미발송군의 구매 모델 차이로 uplift를 추정하는 T-learner."""

    def __init__(self) -> None:
        self.models_: dict[int, Pipeline] = {}
        self.feature_columns_: list[str] = []

    def fit(
        self,
        features: pd.DataFrame,
        treatment: np.ndarray,
        target: np.ndarray,
        base_estimator: BaseEstimator,
    ) -> TLearner:
        """두 발송 그룹에 각각 같은 종류의 구매 모델을 학습한다."""
        if len(features) != len(treatment) or len(features) != len(target):
            raise ValueError("특성, 발송 여부, 구매 여부의 행 수가 서로 다릅니다.")

        self.feature_columns_ = list(features.columns)
        self.models_ = {}

        for treatment_value in (0, 1):
            row_positions = np.flatnonzero(treatment == treatment_value)
            if len(row_positions) == 0:
                raise ValueError(
                    f"학습 데이터에 treatment_flg={treatment_value} 고객이 없습니다."
                )
            if np.unique(target[row_positions]).size < 2:
                raise ValueError(
                    f"treatment_flg={treatment_value} 그룹에 target 값이 "
                    "0과 1 모두 있어야 합니다."
                )

            arm_features = features.iloc[row_positions]
            preprocessor = _make_preprocessor(
                arm_features,
                scale_numeric=isinstance(base_estimator, LogisticRegression),
            )
            model = Pipeline(
                [
                    ("preprocess", preprocessor),
                    ("model", clone(base_estimator)),
                ]
            )
            model.fit(arm_features, target[row_positions])
            self.models_[treatment_value] = model

        return self

    def predict_uplift(self, features: pd.DataFrame) -> np.ndarray:
        """문자 발송 시 구매 확률에서 미발송 시 구매 확률을 뺀다."""
        if not self.models_:
            raise RuntimeError("predict_uplift를 호출하기 전에 fit을 실행해야 합니다.")

        missing = set(self.feature_columns_).difference(features.columns)
        if missing:
            raise ValueError(f"예측 데이터에 특성 열이 없습니다: {sorted(missing)}")

        ordered_features = features.loc[:, self.feature_columns_]
        probability_without_sms = self._purchase_probability(
            self.models_[0], ordered_features
        )
        probability_with_sms = self._purchase_probability(
            self.models_[1], ordered_features
        )
        return probability_with_sms - probability_without_sms

    @staticmethod
    def _purchase_probability(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
        """분류기에서 구매(target=1) 확률을 가져온다."""
        classifier = model.named_steps["model"]
        positive_class_positions = np.flatnonzero(classifier.classes_ == 1)
        if positive_class_positions.size != 1:
            raise ValueError("학습된 분류기에서 target=1 클래스를 찾을 수 없습니다.")
        return model.predict_proba(features)[:, positive_class_positions[0]]


class CausalForestLearner:
    """직접 조건부 처리 효과를 추정하는 EconML causal forest."""

    def __init__(self) -> None:
        self.feature_columns_: list[str] = []
        self.preprocessor_: ColumnTransformer | None = None
        self.model_: CausalForest | None = None

    def fit(
        self,
        features: pd.DataFrame,
        treatment: np.ndarray,
        target: np.ndarray,
    ) -> CausalForestLearner:
        """결측·범주형 전처리를 적용한 뒤 발송 효과 숲을 학습한다."""
        if len(features) != len(treatment) or len(features) != len(target):
            raise ValueError("특성, 발송 여부, 구매 여부의 행 수가 서로 다릅니다.")
        if set(np.unique(treatment)) != {0, 1}:
            raise ValueError("Causal Forest 학습에는 발송군과 미발송군이 모두 필요합니다.")
        if np.unique(target).size < 2:
            raise ValueError("Causal Forest 학습 데이터에 구매 결과가 두 종류 모두 있어야 합니다.")

        self.feature_columns_ = list(features.columns)
        self.preprocessor_ = _make_preprocessor(features, scale_numeric=False)
        transformed_features = self.preprocessor_.fit_transform(features)
        self.model_ = CausalForest(
            n_estimators=200,
            min_samples_split=100,
            min_samples_leaf=50,
            max_samples=0.45,
            max_features="sqrt",
            inference=False,
            n_jobs=-1,
            random_state=SEED,
        )
        self.model_.fit(
            X=transformed_features,
            T=np.asarray(treatment).reshape(-1, 1),
            y=np.asarray(target, dtype=float),
        )
        return self

    def predict_uplift(self, features: pd.DataFrame) -> np.ndarray:
        """각 고객의 문자 발송 조건부 효과를 예측한다."""
        if self.preprocessor_ is None or self.model_ is None:
            raise RuntimeError("predict_uplift를 호출하기 전에 fit을 실행해야 합니다.")

        missing = set(self.feature_columns_).difference(features.columns)
        if missing:
            raise ValueError(f"예측 데이터에 특성 열이 없습니다: {sorted(missing)}")
        transformed_features = self.preprocessor_.transform(
            features.loc[:, self.feature_columns_]
        )
        return _causal_forest_predictions(self.model_, transformed_features)


UpliftEstimator = TLearner | CausalForestLearner


def _causal_forest_predictions(
    model: CausalForest,
    transformed_features: np.ndarray,
) -> np.ndarray:
    """EconML의 단일 처리 효과 예측을 고객별 1차원 점수로 변환한다."""
    predictions = np.asarray(model.predict(transformed_features), dtype=float)
    if predictions.ndim == 2 and predictions.shape[1] == 1:
        predictions = predictions[:, 0]
    if predictions.shape != (len(transformed_features),):
        raise ValueError(
            "Causal Forest가 단일 고객별 처리 효과를 반환하지 않았습니다: "
            f"{predictions.shape}"
        )
    if not np.isfinite(predictions).all():
        raise ValueError("Causal Forest 예측에 결측 또는 무한대 값이 있습니다.")
    return predictions


def build_preprocessing_log(
    raw_train: pd.DataFrame,
    train_features: pd.DataFrame,
    treatment: np.ndarray,
    model: UpliftEstimator,
    model_name: str,
) -> pd.DataFrame:
    """최종 모델에 실제 적용된 전처리와 학습된 값을 특성별로 기록한다."""
    if not (len(raw_train) == len(train_features) == len(treatment)):
        raise ValueError("원본 학습 데이터, 특성, 발송 여부의 행 수가 다릅니다.")

    numeric_columns = train_features.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()
    categorical_columns = [
        column for column in train_features.columns if column not in numeric_columns
    ]

    age_iqr_note = ""
    if "나이" in train_features.columns:
        age = train_features["나이"].dropna()
        if not age.empty:
            q1, q3 = age.quantile([0.25, 0.75])
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            flagged_count = int(((age < lower) | (age > upper)).sum())
            age_iqr_note = (
                f"IQR 범위 {lower:g}~{upper:g}세, 표시 {flagged_count}건; "
                "IQR 기준 제거·클리핑 없음. 0~100세 밖은 마트 단계에서 결측 처리."
            )

    if isinstance(model, CausalForestLearner):
        if model.preprocessor_ is None:
            raise RuntimeError("전처리 로그를 만들기 전에 모델을 학습해야 합니다.")
        preprocessing_specs = [
            ("all", np.arange(len(treatment)), model.preprocessor_)
        ]
    else:
        preprocessing_specs = [
            (
                treatment_value,
                np.flatnonzero(treatment == treatment_value),
                model.models_[treatment_value].named_steps["preprocess"],
            )
            for treatment_value in (0, 1)
        ]

    records: list[dict[str, Any]] = []
    for treatment_value, row_positions, fitted_preprocessor in preprocessing_specs:
        arm_features = train_features.iloc[row_positions]
        arm_raw = raw_train.iloc[row_positions]

        if numeric_columns:
            numeric_pipeline = fitted_preprocessor.named_transformers_["numeric"]
            imputer = numeric_pipeline.named_steps["imputer"]
            indicator_columns = set(imputer.indicator_.features_.tolist())
            scaler = numeric_pipeline.named_steps.get("scaler")

            for column_index, column in enumerate(numeric_columns):
                raw_values = pd.to_numeric(
                    arm_raw[column], errors="coerce"
                ).to_numpy(dtype=float, na_value=np.nan)
                nonfinite_count = int(np.isinf(raw_values).sum())
                missing_count = int(arm_features[column].isna().sum())
                median_source = (
                    "학습 데이터 전체" if treatment_value == "all" else "학습군"
                )
                actions = [f"숫자형 결측을 {median_source} 중앙값으로 대체"]
                if column_index in indicator_columns:
                    actions.append("결측 표시 변수 추가")
                if scaler is not None:
                    actions.append("StandardScaler 표준화")

                records.append(
                    {
                        "model": model_name,
                        "treatment_flg": treatment_value,
                        "training_rows": len(row_positions),
                        "feature": column,
                        "feature_type": "numeric",
                        "missing_before_imputation": missing_count,
                        "infinite_to_missing": nonfinite_count,
                        "imputation_method": "median",
                        "imputation_value": float(imputer.statistics_[column_index]),
                        "missing_indicator_added": column_index in indicator_columns,
                        "scaling": "StandardScaler" if scaler is not None else "none",
                        "scaler_mean": (
                            float(scaler.mean_[column_index]) if scaler is not None else None
                        ),
                        "scaler_scale": (
                            float(scaler.scale_[column_index]) if scaler is not None else None
                        ),
                        "encoding": "none",
                        "learned_categories": "",
                        "actions": "; ".join(actions),
                        "outlier_handling": age_iqr_note if column == "나이" else "",
                    }
                )

        if categorical_columns:
            categorical_pipeline = fitted_preprocessor.named_transformers_["categorical"]
            imputer = categorical_pipeline.named_steps["imputer"]
            encoder = categorical_pipeline.named_steps["onehot"]

            for column_index, column in enumerate(categorical_columns):
                records.append(
                    {
                        "model": model_name,
                        "treatment_flg": treatment_value,
                        "training_rows": len(row_positions),
                        "feature": column,
                        "feature_type": "categorical",
                        "missing_before_imputation": int(
                            arm_features[column].isna().sum()
                        ),
                        "infinite_to_missing": 0,
                        "imputation_method": "constant category",
                        "imputation_value": str(imputer.statistics_[column_index]),
                        "missing_indicator_added": False,
                        "scaling": "none",
                        "scaler_mean": None,
                        "scaler_scale": None,
                        "encoding": "OneHotEncoder (unknown categories ignored)",
                        "learned_categories": " | ".join(
                            str(value) for value in encoder.categories_[column_index]
                        ),
                        "actions": "결측을 __missing__ 범주로 대체; 원-핫 인코딩",
                        "outlier_handling": "",
                    }
                )

    return pd.DataFrame.from_records(records)


def predict_uplift_from_artifact(
    artifact: dict[str, Any],
    features: pd.DataFrame,
) -> np.ndarray:
    """저장된 모델 파일에서 새 고객의 uplift 점수를 계산한다."""
    feature_columns = artifact["feature_columns"]
    prepared_features = _prepare_features(features, feature_columns)
    if artifact.get("model_type") == "causal_forest":
        transformed_features = artifact["preprocessor"].transform(prepared_features)
        return _causal_forest_predictions(
            artifact["causal_forest_model"],
            transformed_features,
        )

    models = artifact["treatment_models"]

    probability_without_sms = TLearner._purchase_probability(
        models[0], prepared_features
    )
    probability_with_sms = TLearner._purchase_probability(
        models[1], prepared_features
    )
    return probability_with_sms - probability_without_sms


def _fitted_model_components(model: UpliftEstimator) -> dict[str, Any]:
    """직렬화할 수 있도록 학습된 estimator와 전처리기를 분리한다."""
    if isinstance(model, CausalForestLearner):
        if model.preprocessor_ is None or model.model_ is None:
            raise RuntimeError("모델 파일을 만들기 전에 Causal Forest를 학습해야 합니다.")
        return {
            "model_type": "causal_forest",
            "causal_forest_model": model.model_,
            "preprocessor": model.preprocessor_,
        }
    return {
        "model_type": "t_learner",
        "treatment_models": model.models_,
    }


def _candidate_estimators() -> dict[str, BaseEstimator]:
    """T-learner 비교용 분류기를 반환한다."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=SEED,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=120,
            max_leaf_nodes=15,
            min_samples_leaf=50,
            l2_regularization=1.0,
            random_state=SEED,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            min_samples_leaf=50,
            n_jobs=-1,
            random_state=SEED,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=SEED,
            verbosity=-1,
        ),
    }


def _fit_candidate_model(
    model_name: str,
    train_features: pd.DataFrame,
    train_treatment: np.ndarray,
    train_target: np.ndarray,
) -> UpliftEstimator:
    """이름에 맞는 T-learner 또는 직접 효과 추정기를 학습한다."""
    if model_name == "causal_forest":
        return CausalForestLearner().fit(
            train_features,
            train_treatment,
            train_target,
        )

    estimators = _candidate_estimators()
    if model_name not in estimators:
        raise ValueError(
            f"알 수 없는 모델 이름입니다: {model_name}. 사용할 수 있는 이름: "
            f"{sorted([*estimators, 'causal_forest'])}"
        )
    return TLearner().fit(
        train_features,
        train_treatment,
        train_target,
        estimators[model_name],
    )


def _rank_order(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """높은 uplift 점수부터 정렬하고 점수가 같은 고객은 무작위 순서로 둔다."""
    if not np.isfinite(scores).all():
        raise ValueError("고객 uplift 점수에 결측 또는 무한대 값이 있습니다.")

    tie_breaker = rng.random(len(scores))
    return np.lexsort((tie_breaker, -scores))


def _top_count(total: int, share: float) -> int:
    """발송 비율에 해당하는 고객 수를 계산한다."""
    if not 0 < share <= 1:
        raise ValueError("발송 비율은 0보다 크고 1 이하여야 합니다.")
    return min(total, max(1, int(np.ceil(total * share))))


def _mean_uplift(target: np.ndarray, treatment: np.ndarray) -> float:
    """선택된 고객 집합에서 발송군과 미발송군의 구매율 차이를 계산한다."""
    treated = treatment == 1
    control = treatment == 0
    if not treated.any() or not control.any():
        raise ValueError("uplift 계산을 위해 발송군과 미발송군이 모두 필요합니다.")
    return float(target[treated].mean() - target[control].mean())


def _evaluate_rankings(
    target: np.ndarray,
    treatment: np.ndarray,
    rankings: dict[str, np.ndarray],
    shares: tuple[float, ...],
    seed: int,
) -> tuple[pd.DataFrame, float]:
    """점수 상위 고객의 uplift와 무작위 발송 대비 차이를 계산한다."""
    total = len(target)
    random_baseline = _mean_uplift(target, treatment)
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []

    for method, scores in rankings.items():
        order = _rank_order(scores, rng)

        for share in shares:
            selected_count = _top_count(total, share)
            selected_positions = order[:selected_count]
            selected_target = target[selected_positions]
            selected_treatment = treatment[selected_positions]

            treated = selected_treatment == 1
            control = selected_treatment == 0
            effect = _mean_uplift(selected_target, selected_treatment)

            records.append(
                {
                    "method": method,
                    "send_share": share,
                    "selected_customers": selected_count,
                    "treated_purchase_rate": float(selected_target[treated].mean()),
                    "control_purchase_rate": float(selected_target[control].mean()),
                    "uplift": effect,
                    "incremental_purchases_est": selected_count * effect,
                    "random_baseline_uplift": random_baseline,
                    "uplift_gain_vs_random": effect - random_baseline,
                }
            )

    return pd.DataFrame.from_records(records), random_baseline


def _qini_evaluation(
    target: np.ndarray,
    treatment: np.ndarray,
    rankings: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """고객 순위별 Qini 누적 곡선, AUUC와 무작위 기준 대비 Qini 계수를 계산한다."""
    if len(target) == 0 or len(target) != len(treatment):
        raise ValueError("Qini 계산을 위해 같은 길이의 비어 있지 않은 배열이 필요합니다.")

    treated_count = int((treatment == 1).sum())
    control_count = int((treatment == 0).sum())
    if treated_count == 0 or control_count == 0:
        raise ValueError("Qini 계산을 위해 발송군과 미발송군이 모두 필요합니다.")

    total_customers = len(target)
    control_weight = treated_count / control_count
    sampled_positions = np.unique(
        np.linspace(
            0,
            total_customers,
            num=min(101, total_customers + 1),
            dtype=np.int64,
        )
    )
    curve_records: list[dict[str, Any]] = []
    metric_records: list[dict[str, Any]] = []
    full_population_gain: float | None = None

    for ranking_index, (method, scores) in enumerate(rankings.items()):
        if len(scores) != total_customers:
            raise ValueError(f"{method} 점수와 평가 데이터의 행 수가 다릅니다.")

        order = _rank_order(
            scores,
            np.random.default_rng(SEED + 2 + ranking_index),
        )
        ranked_treatment = treatment[order]
        ranked_target = target[order]
        incremental_responses = ranked_target * np.where(
            ranked_treatment == 1,
            1.0,
            -control_weight,
        )
        cumulative_gain = np.concatenate(
            ([0.0], np.cumsum(incremental_responses, dtype=float))
        )
        cumulative_share = np.arange(total_customers + 1) / total_customers
        auuc = float(np.trapezoid(cumulative_gain, x=cumulative_share))
        final_gain = float(cumulative_gain[-1])
        random_auuc = final_gain / 2
        full_population_gain = final_gain

        metric_records.append(
            {
                "method": method,
                "auuc": auuc,
                "random_auuc": random_auuc,
                "qini_coefficient": auuc - random_auuc,
                "full_population_incremental_responses": final_gain,
                "customers": total_customers,
            }
        )
        for position in sampled_positions:
            curve_records.append(
                {
                    "method": method,
                    "send_share": position / total_customers,
                    "cumulative_incremental_responses": float(
                        cumulative_gain[position]
                    ),
                }
            )

    if full_population_gain is None:
        raise ValueError("Qini 계산에 사용할 고객 순위가 없습니다.")

    random_auuc = full_population_gain / 2
    metric_records.append(
        {
            "method": "random_baseline",
            "auuc": random_auuc,
            "random_auuc": random_auuc,
            "qini_coefficient": 0.0,
            "full_population_incremental_responses": full_population_gain,
            "customers": total_customers,
        }
    )
    for position in sampled_positions:
        share = position / total_customers
        curve_records.append(
            {
                "method": "random_baseline",
                "send_share": share,
                "cumulative_incremental_responses": share * full_population_gain,
            }
        )

    return (
        pd.DataFrame.from_records(curve_records),
        pd.DataFrame.from_records(metric_records),
    )


def _bootstrap_intervals(
    target: np.ndarray,
    treatment: np.ndarray,
    rankings: dict[str, np.ndarray],
    shares: tuple[float, ...],
    replicates: int,
    seed: int,
) -> tuple[dict[tuple[str, float], dict[str, tuple[float, float]]], tuple[float, float]]:
    """발송·미발송 인원수를 유지한 고객 부트스트랩으로 95% 구간을 계산한다."""
    rng = np.random.default_rng(seed)
    arm_positions = {
        value: np.flatnonzero(treatment == value) for value in (0, 1)
    }
    if any(len(positions) == 0 for positions in arm_positions.values()):
        raise ValueError("부트스트랩을 위해 발송군과 미발송군이 모두 필요합니다.")

    uplift_samples: dict[tuple[str, float], list[float]] = {
        (method, share): [] for method in rankings for share in shares
    }
    gain_samples: dict[tuple[str, float], list[float]] = {
        (method, share): [] for method in rankings for share in shares
    }
    random_samples: list[float] = []

    for _ in range(replicates):
        # 원래의 발송·미발송 인원수를 유지하면서 각 그룹 안에서 고객을 재표집한다.
        bootstrap_positions = np.concatenate(
            [
                rng.choice(arm_positions[value], size=len(arm_positions[value]), replace=True)
                for value in (0, 1)
            ]
        )
        bootstrap_treatment = treatment[bootstrap_positions]
        bootstrap_target = target[bootstrap_positions]
        random_uplift = _mean_uplift(bootstrap_target, bootstrap_treatment)
        random_samples.append(random_uplift)

        for method, scores in rankings.items():
            bootstrap_scores = scores[bootstrap_positions]
            order = _rank_order(bootstrap_scores, rng)

            for share in shares:
                selected_count = _top_count(len(bootstrap_positions), share)
                selected_positions = bootstrap_positions[order[:selected_count]]
                selected_uplift = _mean_uplift(
                    target[selected_positions],
                    treatment[selected_positions],
                )
                key = (method, share)
                uplift_samples[key].append(selected_uplift)
                gain_samples[key].append(selected_uplift - random_uplift)

    def percentile_interval(samples: list[float]) -> tuple[float, float]:
        lower, upper = np.percentile(samples, [2.5, 97.5])
        return float(lower), float(upper)

    intervals: dict[tuple[str, float], dict[str, tuple[float, float]]] = {}
    for key in uplift_samples:
        intervals[key] = {
            "uplift": percentile_interval(uplift_samples[key]),
            "gain": percentile_interval(gain_samples[key]),
        }

    return intervals, percentile_interval(random_samples)


def _validation_metrics(
    learner: UpliftEstimator,
    features: pd.DataFrame,
    target: np.ndarray,
    treatment: np.ndarray,
) -> dict[str, float]:
    """내부 검증 데이터에서 여러 발송량의 uplift를 구한다."""
    scores = learner.predict_uplift(features)
    rng = np.random.default_rng(SEED)
    order = _rank_order(scores, rng)
    metrics: dict[str, float] = {}

    for share in MODEL_SELECTION_SHARES:
        selected_count = _top_count(len(target), share)
        selected = order[:selected_count]
        metrics[f"uplift_at_{int(share * 100)}pct"] = _mean_uplift(
            target[selected],
            treatment[selected],
        )

    return metrics


def load_training_data(
    train_path: Path = TRAIN_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    """테스트 데이터를 열지 않고 학습 데이터와 고객 특성을 준비한다."""
    if not train_path.exists():
        raise FileNotFoundError(f"학습 데이터 파일을 찾을 수 없습니다: {train_path}")

    train = pd.read_parquet(train_path)
    feature_columns = _feature_columns(train)

    if train[ID_COLUMN].isna().any():
        raise ValueError(f"{ID_COLUMN} 열에 결측값이 있습니다.")
    if train[ID_COLUMN].duplicated().any():
        raise ValueError(f"{ID_COLUMN} 값은 학습 데이터에서 고유해야 합니다.")

    train_treatment = _validate_binary_column(train[TREATMENT_COLUMN], TREATMENT_COLUMN)
    train_target = _validate_binary_column(train[TARGET_COLUMN], TARGET_COLUMN)
    train_features = _prepare_features(train, feature_columns)

    return (
        train,
        train_features,
        train_treatment,
        train_target,
        feature_columns,
    )


def compare_candidate_models(
    train_features: pd.DataFrame,
    train_treatment: np.ndarray,
    train_target: np.ndarray,
) -> tuple[pd.DataFrame, str]:
    """학습 데이터 내부 검증으로 후보 모델을 비교하고 선택 모델 이름을 반환한다."""
    if not (
        len(train_features) == len(train_treatment) == len(train_target)
    ):
        raise ValueError("특성, 발송 여부, 구매 여부의 행 수가 서로 다릅니다.")

    strata = pd.Series(
        [f"{treatment}_{target}" for treatment, target in zip(train_treatment, train_target)]
    )
    fit_positions, validation_positions = train_test_split(
        np.arange(len(train_features)),
        test_size=VALIDATION_SIZE,
        stratify=strata,
        random_state=SEED,
    )

    validation_features = train_features.iloc[validation_positions]
    validation_treatment = train_treatment[validation_positions]
    validation_target = train_target[validation_positions]
    validation_records: list[dict[str, Any]] = []

    candidate_names = [*_candidate_estimators(), "causal_forest"]
    for name in candidate_names:
        candidate = _fit_candidate_model(
            name,
            train_features.iloc[fit_positions],
            train_treatment[fit_positions],
            train_target[fit_positions],
        )
        metrics = _validation_metrics(
            candidate,
            validation_features,
            validation_target,
            validation_treatment,
        )
        # 발송량이 미정이므로 10~50% 구간 uplift의 평균으로 모델을 고른다.
        validation_records.append(
            {
                "model": name,
                **metrics,
                "mean_uplift_for_selection": float(np.mean(list(metrics.values()))),
            }
        )

    validation_report = pd.DataFrame(validation_records).sort_values(
        "mean_uplift_for_selection",
        ascending=False,
    ).reset_index(drop=True)
    selected_model_name = str(validation_report.iloc[0]["model"])
    return validation_report, selected_model_name


def fit_selected_model(
    train_features: pd.DataFrame,
    train_treatment: np.ndarray,
    train_target: np.ndarray,
    model_name: str,
) -> UpliftEstimator:
    """선택된 모델 종류를 전체 학습 데이터에 다시 적합한다."""
    return _fit_candidate_model(
        model_name,
        train_features,
        train_treatment,
        train_target,
    )


def evaluate_test_data(
    model: UpliftEstimator,
    train_ids: pd.Series,
    feature_columns: list[str],
    test_path: Path = TEST_PATH,
    bootstrap_replicates: int = 300,
    send_fraction: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """고정 테스트 셋에서 발송 정책과 Qini/AUUC 순위 지표를 평가한다."""
    """선택이 끝난 모델을 고정 테스트 데이터에서 평가한다."""
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates는 1 이상이어야 합니다.")
    if send_fraction is not None and not 0 < send_fraction <= 1:
        raise ValueError("send_fraction은 0보다 크고 1 이하여야 합니다.")
    if not test_path.exists():
        raise FileNotFoundError(f"평가 데이터 파일을 찾을 수 없습니다: {test_path}")

    test = pd.read_parquet(test_path)
    required_columns = {ID_COLUMN, TREATMENT_COLUMN, TARGET_COLUMN}
    missing_columns = required_columns.difference(test.columns)
    if missing_columns:
        raise ValueError(f"평가 데이터에 필수 열이 없습니다: {sorted(missing_columns)}")
    if test[ID_COLUMN].isna().any() or test[ID_COLUMN].duplicated().any():
        raise ValueError(f"평가 데이터의 {ID_COLUMN} 값은 결측 없이 고유해야 합니다.")
    if set(train_ids).intersection(test[ID_COLUMN]):
        raise ValueError("학습 데이터와 평가 데이터에 같은 고객 ID가 있습니다.")
    if "구매횟수" not in feature_columns:
        raise ValueError("구매 이력 기준선에 필요한 '구매횟수' 열이 없습니다.")

    test_treatment = _validate_binary_column(test[TREATMENT_COLUMN], TREATMENT_COLUMN)
    test_target = _validate_binary_column(test[TARGET_COLUMN], TARGET_COLUMN)
    test_features = _prepare_features(test, feature_columns)

    # 모델 점수, 구매 이력 상위, 구매횟수 하위 규칙을 같은 고객 집합에서 비교한다.
    uplift_scores = model.predict_uplift(test_features)
    purchase_count = test_features["구매횟수"].to_numpy(dtype=float)
    rankings = {
        "uplift_model": uplift_scores,
        "purchase_history": purchase_count,
        "low_purchase_count_rule": -purchase_count,
    }
    point_metrics, _ = _evaluate_rankings(
        test_target,
        test_treatment,
        rankings,
        EVALUATION_SHARES,
        SEED,
    )
    intervals, random_interval = _bootstrap_intervals(
        test_target,
        test_treatment,
        rankings,
        EVALUATION_SHARES,
        bootstrap_replicates,
        SEED + 1,
    )
    qini_curve_report, qini_metrics_report = _qini_evaluation(
        test_target,
        test_treatment,
        rankings,
    )

    metric_records: list[dict[str, Any]] = []
    for record in point_metrics.to_dict(orient="records"):
        key = (record["method"], record["send_share"])
        uplift_lower, uplift_upper = intervals[key]["uplift"]
        gain_lower, gain_upper = intervals[key]["gain"]
        count = int(record["selected_customers"])
        metric_records.append(
            {
                **record,
                "uplift_pp": record["uplift"] * 100,
                "uplift_ci_lower_pp": uplift_lower * 100,
                "uplift_ci_upper_pp": uplift_upper * 100,
                "incremental_purchases_ci_lower": count * uplift_lower,
                "incremental_purchases_ci_upper": count * uplift_upper,
                "incremental_purchases_gain_vs_random": (
                    count * record["uplift_gain_vs_random"]
                ),
                "incremental_purchases_gain_ci_lower": count * gain_lower,
                "incremental_purchases_gain_ci_upper": count * gain_upper,
                "random_baseline_uplift_ci_lower_pp": random_interval[0] * 100,
                "random_baseline_uplift_ci_upper_pp": random_interval[1] * 100,
                "uplift_gain_vs_random_pp": record["uplift_gain_vs_random"] * 100,
                "uplift_gain_vs_random_ci_lower_pp": gain_lower * 100,
                "uplift_gain_vs_random_ci_upper_pp": gain_upper * 100,
            }
        )

    test_report = pd.DataFrame(metric_records)

    # 테스트 고객 점수표에는 발송 전 특성, 발송 여부, 구매 결과를 넣지 않는다.
    score_rng = np.random.default_rng(SEED)
    customer_order = _rank_order(uplift_scores, score_rng)
    customer_ranks = np.empty(len(test), dtype=np.int64)
    customer_ranks[customer_order] = np.arange(1, len(test) + 1)
    customer_scores = pd.DataFrame(
        {
            ID_COLUMN: test[ID_COLUMN].to_numpy(),
            "predicted_uplift": uplift_scores,
            "predicted_uplift_pp": uplift_scores * 100,
            "rank": customer_ranks,
        }
    ).sort_values("rank")

    if send_fraction is not None:
        selected_count = _top_count(len(test), send_fraction)
        customer_scores["recommend_sms"] = customer_scores["rank"] <= selected_count

    return test_report, customer_scores, qini_curve_report, qini_metrics_report


def save_results(
    output_dir: Path,
    validation_report: pd.DataFrame,
    test_report: pd.DataFrame,
    qini_curve_report: pd.DataFrame,
    qini_metrics_report: pd.DataFrame,
    customer_scores: pd.DataFrame,
    preprocessing_log: pd.DataFrame,
    final_model: UpliftEstimator,
    selected_model_name: str,
    feature_columns: list[str],
    training_rows: int,
    validation_selection_score: float,
) -> dict[str, Path]:
    """평가표·고객 점수·최종 uplift 모델을 저장하고 파일 경로를 반환한다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "validation": output_dir / "uplift_validation_comparison.csv",
        "test_evaluation": output_dir / "uplift_test_policy_evaluation.csv",
        "qini_curve": output_dir / "uplift_qini_curve.csv",
        "qini_metrics": output_dir / "uplift_qini_metrics.csv",
        "customer_scores": output_dir / "uplift_test_customer_scores.csv",
        "preprocessing_log": output_dir / "uplift_preprocessing_log.csv",
        "model": output_dir / "uplift_model.joblib",
    }

    validation_report.to_csv(paths["validation"], index=False, encoding="utf-8-sig")
    test_report.to_csv(paths["test_evaluation"], index=False, encoding="utf-8-sig")
    qini_curve_report.to_csv(paths["qini_curve"], index=False, encoding="utf-8-sig")
    qini_metrics_report.to_csv(paths["qini_metrics"], index=False, encoding="utf-8-sig")
    customer_scores.to_csv(paths["customer_scores"], index=False, encoding="utf-8-sig")
    preprocessing_log.to_csv(
        paths["preprocessing_log"],
        index=False,
        encoding="utf-8-sig",
    )

    # 저장된 모델은 predict_uplift_from_artifact에서 다시 불러올 수 있다.
    joblib.dump(
        {
            **_fitted_model_components(final_model),
            "model_name": selected_model_name,
            "feature_columns": feature_columns,
            "validation_selection_score": validation_selection_score,
            "training_rows": training_rows,
            "seed": SEED,
        },
        paths["model"],
    )
    return paths


def run(
    train_path: Path = TRAIN_PATH,
    test_path: Path = TEST_PATH,
    output_dir: Path = OUTPUT_DIR,
    send_fraction: float | None = None,
    bootstrap_replicates: int = 300,
) -> None:
    """모델 비교, 최종 학습, 테스트 평가, 고객별 점수 저장을 순서대로 실행한다."""
    if send_fraction is not None and not 0 < send_fraction <= 1:
        raise ValueError("--send-fraction은 0보다 크고 1 이하여야 합니다.")
    if bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates는 1 이상이어야 합니다.")

    print("[1/5] 학습 데이터를 확인합니다. 테스트 데이터는 아직 읽지 않습니다.")
    (
        train,
        train_features,
        train_treatment,
        train_target,
        feature_columns,
    ) = load_training_data(train_path)

    # 1) 학습 데이터 내부 검증으로 모델 종류를 정한다.
    print("[2/5] 학습 데이터 내부에서 후보 uplift 모델을 비교합니다.")
    validation_report, selected_model_name = compare_candidate_models(
        train_features,
        train_treatment,
        train_target,
    )
    print(f"  선택된 모델: {selected_model_name}")

    # 2) 검증에서 고른 모델을 전체 학습 데이터로 다시 학습한다.
    print("[3/5] 선택된 모델을 전체 학습 데이터로 다시 학습합니다.")
    final_model = fit_selected_model(
        train_features,
        train_treatment,
        train_target,
        selected_model_name,
    )
    preprocessing_log = build_preprocessing_log(
        train,
        train_features,
        train_treatment,
        final_model,
        selected_model_name,
    )

    # 3) 학습·모델 선택이 끝난 뒤 고정 테스트 데이터로 최종 평가한다.
    print("[4/5] 고정된 테스트 데이터에서 발송량별 성능을 평가합니다.")
    (
        test_report,
        customer_scores,
        qini_curve_report,
        qini_metrics_report,
    ) = evaluate_test_data(
        final_model,
        train[ID_COLUMN],
        feature_columns,
        test_path,
        bootstrap_replicates,
        send_fraction,
    )

    # 4) 노트북에서도 같은 함수를 단계별로 호출할 수 있게 저장을 분리한다.
    print("[5/5] 결과 파일과 최종 모델을 저장합니다.")
    paths = save_results(
        output_dir,
        validation_report,
        test_report,
        qini_curve_report,
        qini_metrics_report,
        customer_scores,
        preprocessing_log,
        final_model,
        selected_model_name,
        feature_columns,
        len(train),
        float(validation_report.iloc[0]["mean_uplift_for_selection"]),
    )
    print(f"  검증 비교: {paths['validation']}")
    print(f"  테스트 평가: {paths['test_evaluation']}")
    print(f"  Qini 곡선: {paths['qini_curve']}")
    print(f"  Qini/AUUC 지표: {paths['qini_metrics']}")
    print(f"  고객별 점수: {paths['customer_scores']}")
    print(f"  전처리 로그: {paths['preprocessing_log']}")
    print(f"  최종 모델: {paths['model']}")
    print("\n테스트 성능 요약 (uplift는 퍼센트포인트):")
    print(
        test_report[
            [
                "method",
                "send_share",
                "selected_customers",
                "uplift_pp",
                "uplift_ci_lower_pp",
                "uplift_ci_upper_pp",
                "uplift_gain_vs_random_pp",
            ]
        ].to_string(index=False)
    )
    print("\nQini/AUUC 순위 지표 (Qini 계수는 무작위 기준 대비 면적 차이):")
    print(
        qini_metrics_report.sort_values(
            "qini_coefficient",
            ascending=False,
        ).to_string(index=False)
    )


def _parse_args() -> argparse.Namespace:
    """명령줄 옵션을 읽는다."""
    parser = argparse.ArgumentParser(
        description="문자 발송 uplift 모델을 학습하고 고정 테스트 셋에서 평가합니다."
    )
    parser.add_argument("--train", type=Path, default=TRAIN_PATH, help="학습 parquet 경로")
    parser.add_argument("--test", type=Path, default=TEST_PATH, help="평가 parquet 경로")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="모델·점수·평가 파일 저장 폴더",
    )
    parser.add_argument(
        "--send-fraction",
        type=float,
        default=None,
        help="고객별 결과에 발송 추천 여부를 추가할 비율 (예: 0.2)",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=300,
        help="테스트 신뢰구간 계산에 사용할 부트스트랩 반복 수",
    )
    return parser.parse_args()


def main() -> None:
    """명령줄에서 실행할 때의 진입점."""
    args = _parse_args()
    run(
        train_path=args.train,
        test_path=args.test,
        output_dir=args.output_dir,
        send_fraction=args.send_fraction,
        bootstrap_replicates=args.bootstrap_replicates,
    )


if __name__ == "__main__":
    main()
