"""문자 발송 효과를 S-learner로 학습하고 평가한다.

실행 예:
    python -m src.s_learner
    python -m src.s_learner --send-fraction 0.2
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.uplift_model import (
    ID_COLUMN,
    OUTPUT_DIR as BASE_OUTPUT_DIR,
    SEED,
    TARGET_COLUMN,
    TEST_PATH,
    TREATMENT_COLUMN,
    TRAIN_PATH,
    UpliftEstimator,
    _candidate_estimators,
    _make_preprocessor,
    _prepare_features,
    _validate_binary_column,
    _validation_metrics,
    evaluate_test_data,
    load_training_data as _load_training_data,
)


OUTPUT_DIR = BASE_OUTPUT_DIR / "s_learner"
VALIDATION_SIZE = 0.25
RQ2_FEATURES = [
    "구매횟수",
    "나이",
    "최근30일구매금액",
    "포인트사용비율",
    "평균구매금액",
    "가입기간",
    "주류비중",
]


class SLearner:
    """발송 여부를 입력 특성에 포함하는 단일 구매 모델 S-learner."""

    def __init__(self) -> None:
        self.feature_columns_: list[str] = []
        self.model_: Pipeline | None = None

    def fit(
        self,
        features: pd.DataFrame,
        treatment: np.ndarray,
        target: np.ndarray,
        base_estimator: BaseEstimator,
    ) -> SLearner:
        """발송 여부를 특성으로 추가해 단일 결과 모델을 학습한다."""
        if len(features) != len(treatment) or len(features) != len(target):
            raise ValueError("특성, 발송 여부, 구매 여부의 행 수가 서로 다릅니다.")
        if TREATMENT_COLUMN in features.columns:
            raise ValueError(
                f"{TREATMENT_COLUMN}은 별도 인자로 전달해야 하며 특성에 중복할 수 없습니다."
            )

        treatment_values = _validate_binary_column(
            pd.Series(treatment),
            TREATMENT_COLUMN,
        )
        target_values = _validate_binary_column(pd.Series(target), TARGET_COLUMN)
        if set(np.unique(treatment_values)) != {0, 1}:
            raise ValueError("S-learner 학습에는 발송군과 미발송군이 모두 필요합니다.")
        if set(np.unique(target_values)) != {0, 1}:
            raise ValueError("S-learner 학습 데이터에 구매 결과가 두 종류 모두 있어야 합니다.")

        self.feature_columns_ = list(features.columns)
        model_features = self._with_treatment(features, treatment_values)
        preprocessor = _make_preprocessor(
            model_features,
            scale_numeric=isinstance(base_estimator, LogisticRegression),
        )
        self.model_ = Pipeline(
            [
                ("preprocess", preprocessor),
                ("model", clone(base_estimator)),
            ]
        )
        self.model_.fit(model_features, target_values)
        return self

    def predict_uplift(self, features: pd.DataFrame) -> np.ndarray:
        """같은 고객에 대해 발송·미발송 확률 차이를 계산한다."""
        if self.model_ is None:
            raise RuntimeError("predict_uplift를 호출하기 전에 fit을 실행해야 합니다.")

        prepared_features = _prepare_features(features, self.feature_columns_)
        without_sms = self._with_treatment(
            prepared_features,
            np.zeros(len(prepared_features), dtype=np.int8),
        )
        with_sms = self._with_treatment(
            prepared_features,
            np.ones(len(prepared_features), dtype=np.int8),
        )
        probability_without_sms = self._purchase_probability(without_sms)
        probability_with_sms = self._purchase_probability(with_sms)
        return probability_with_sms - probability_without_sms

    @staticmethod
    def _with_treatment(
        features: pd.DataFrame,
        treatment: np.ndarray,
    ) -> pd.DataFrame:
        if len(features) != len(treatment):
            raise ValueError("특성과 발송 여부의 행 수가 서로 다릅니다.")
        if TREATMENT_COLUMN in features.columns:
            raise ValueError(
                f"{TREATMENT_COLUMN}은 고객 특성 입력에 이미 포함되어 있습니다."
            )
        model_features = features.copy()
        model_features[TREATMENT_COLUMN] = treatment
        return model_features

    def _purchase_probability(self, features: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("predict_uplift를 호출하기 전에 fit을 실행해야 합니다.")
        classifier = self.model_.named_steps["model"]
        positive_positions = np.flatnonzero(classifier.classes_ == 1)
        if positive_positions.size != 1:
            raise ValueError("학습된 분류기에서 target=1 클래스를 찾을 수 없습니다.")
        return self.model_.predict_proba(features)[:, positive_positions[0]]


def load_training_data(
    train_path: Path = TRAIN_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    """기존 분할·검증 규칙을 사용해 S-learner 학습 데이터를 불러온다."""
    return _load_training_data(train_path)


def _fit_candidate_model(
    model_name: str,
    features: pd.DataFrame,
    treatment: np.ndarray,
    target: np.ndarray,
) -> SLearner:
    estimators = _candidate_estimators()
    if model_name not in estimators:
        raise ValueError(
            f"알 수 없는 S-learner 모델입니다: {model_name}. "
            f"사용할 수 있는 이름: {sorted(estimators)}"
        )
    return SLearner().fit(features, treatment, target, estimators[model_name])


def compare_candidate_models(
    train_features: pd.DataFrame,
    train_treatment: np.ndarray,
    train_target: np.ndarray,
) -> tuple[pd.DataFrame, str]:
    """학습 데이터 내부 검증으로 네 S-learner 후보를 비교한다."""
    if not (
        len(train_features) == len(train_treatment) == len(train_target)
    ):
        raise ValueError("특성, 발송 여부, 구매 여부의 행 수가 서로 다릅니다.")

    strata = pd.Series(
        [
            f"{treatment}_{target}"
            for treatment, target in zip(train_treatment, train_target)
        ]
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
    records: list[dict[str, Any]] = []

    for model_name in _candidate_estimators():
        candidate = _fit_candidate_model(
            model_name,
            train_features.iloc[fit_positions],
            train_treatment[fit_positions],
            train_target[fit_positions],
        )
        metrics = _validation_metrics(
            cast(UpliftEstimator, candidate),
            validation_features,
            validation_target,
            validation_treatment,
        )
        records.append(
            {
                "model": model_name,
                **metrics,
                "mean_uplift_for_selection": float(np.mean(list(metrics.values()))),
            }
        )

    report = pd.DataFrame(records).sort_values(
        "mean_uplift_for_selection",
        ascending=False,
    ).reset_index(drop=True)
    return report, str(report.iloc[0]["model"])


def fit_selected_model(
    train_features: pd.DataFrame,
    train_treatment: np.ndarray,
    train_target: np.ndarray,
    model_name: str,
) -> SLearner:
    """내부 검증에서 고른 S-learner를 전체 학습 데이터에 적합한다."""
    return _fit_candidate_model(
        model_name,
        train_features,
        train_treatment,
        train_target,
    )


def build_preprocessing_log(
    raw_train: pd.DataFrame,
    train_features: pd.DataFrame,
    treatment: np.ndarray,
    model: SLearner,
    model_name: str,
) -> pd.DataFrame:
    """S-learner 입력 특성과 학습된 전처리 값을 특성별로 기록한다."""
    if not (len(raw_train) == len(train_features) == len(treatment)):
        raise ValueError("원본 학습 데이터, 특성, 발송 여부의 행 수가 다릅니다.")
    if model.model_ is None:
        raise RuntimeError("전처리 로그를 만들기 전에 모델을 학습해야 합니다.")

    model_features = model._with_treatment(train_features, treatment)
    preprocessor = model.model_.named_steps["preprocess"]
    numeric_columns = model_features.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()
    categorical_columns = [
        column for column in model_features.columns if column not in numeric_columns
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

    records: list[dict[str, Any]] = []
    if numeric_columns:
        numeric_pipeline = preprocessor.named_transformers_["numeric"]
        imputer = numeric_pipeline.named_steps["imputer"]
        indicator_columns = set(imputer.indicator_.features_.tolist())
        scaler = numeric_pipeline.named_steps.get("scaler")
        for column_index, column in enumerate(numeric_columns):
            raw_values = pd.to_numeric(
                raw_train[column],
                errors="coerce",
            ).to_numpy(dtype=float, na_value=np.nan)
            nonfinite_count = int(np.isinf(raw_values).sum())
            missing_count = int(model_features[column].isna().sum())
            actions = ["숫자형 결측을 학습 데이터 전체 중앙값으로 대체"]
            if column_index in indicator_columns:
                actions.append("결측 표시 변수 추가")
            if scaler is not None:
                actions.append("StandardScaler 표준화")
            records.append(
                {
                    "model": model_name,
                    "treatment_flg": "all",
                    "training_rows": len(model_features),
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
                        float(scaler.scale_[column_index])
                        if scaler is not None
                        else None
                    ),
                    "encoding": "none",
                    "learned_categories": "",
                    "actions": "; ".join(actions),
                    "outlier_handling": age_iqr_note if column == "나이" else "",
                }
            )

    if categorical_columns:
        categorical_pipeline = preprocessor.named_transformers_["categorical"]
        imputer = categorical_pipeline.named_steps["imputer"]
        encoder = categorical_pipeline.named_steps["onehot"]
        for column_index, column in enumerate(categorical_columns):
            records.append(
                {
                    "model": model_name,
                    "treatment_flg": "all",
                    "training_rows": len(model_features),
                    "feature": column,
                    "feature_type": "categorical",
                    "missing_before_imputation": int(model_features[column].isna().sum()),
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
    """저장된 S-learner 파이프라인으로 새 고객의 uplift를 계산한다."""
    if artifact.get("model_type") != "s_learner":
        raise ValueError("S-learner 모델 아티팩트가 아닙니다.")
    feature_columns = artifact["feature_columns"]
    prepared_features = _prepare_features(features, feature_columns)
    pipeline = artifact["model"]
    without_sms = SLearner._with_treatment(
        prepared_features,
        np.zeros(len(prepared_features), dtype=np.int8),
    )
    with_sms = SLearner._with_treatment(
        prepared_features,
        np.ones(len(prepared_features), dtype=np.int8),
    )
    classifier = pipeline.named_steps["model"]
    positive_positions = np.flatnonzero(classifier.classes_ == 1)
    if positive_positions.size != 1:
        raise ValueError("학습된 분류기에서 target=1 클래스를 찾을 수 없습니다.")
    return pipeline.predict_proba(with_sms)[:, positive_positions[0]] - pipeline.predict_proba(
        without_sms
    )[:, positive_positions[0]]


def save_results(
    output_dir: Path,
    validation_report: pd.DataFrame,
    test_report: pd.DataFrame,
    qini_curve_report: pd.DataFrame,
    qini_metrics_report: pd.DataFrame,
    customer_scores: pd.DataFrame,
    preprocessing_log: pd.DataFrame,
    final_model: SLearner,
    selected_model_name: str,
    feature_columns: list[str],
    training_rows: int,
    validation_selection_score: float,
) -> dict[str, Path]:
    """S-learner의 평가표·점수·전처리 로그·모델을 별도 폴더에 저장한다."""
    if final_model.model_ is None:
        raise RuntimeError("모델 파일을 만들기 전에 S-learner를 학습해야 합니다.")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "validation": output_dir / "validation_comparison.csv",
        "test_evaluation": output_dir / "test_policy_evaluation.csv",
        "qini_curve": output_dir / "qini_curve.csv",
        "qini_metrics": output_dir / "qini_metrics.csv",
        "customer_scores": output_dir / "test_customer_scores.csv",
        "preprocessing_log": output_dir / "preprocessing_log.csv",
        "model": output_dir / "s_learner_model.joblib",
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
    joblib.dump(
        {
            "model_type": "s_learner",
            "model": final_model.model_,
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
) -> dict[str, Any]:
    """모델 선택부터 테스트 평가와 결과 저장까지 실행한다."""
    if send_fraction is not None and not 0 < send_fraction <= 1:
        raise ValueError("--send-fraction은 0보다 크고 1 이하여야 합니다.")
    if bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates는 1 이상이어야 합니다.")

    print("[1/5] 학습 데이터를 확인합니다. 테스트 데이터는 아직 읽지 않습니다.")
    train, features, treatment, target, feature_columns = load_training_data(train_path)
    print("[2/5] 내부 검증에서 S-learner 후보를 비교합니다.")
    validation_report, selected_model_name = compare_candidate_models(
        features,
        treatment,
        target,
    )
    print(f"  선택된 S-learner: {selected_model_name}")

    print("[3/5] 선택한 모델을 전체 학습 데이터로 다시 학습합니다.")
    final_model = fit_selected_model(features, treatment, target, selected_model_name)
    preprocessing_log = build_preprocessing_log(
        train,
        features,
        treatment,
        final_model,
        selected_model_name,
    )

    print("[4/5] 고정 테스트 데이터에서 발송 정책을 평가합니다.")
    test_report, customer_scores, qini_curve, qini_metrics = evaluate_test_data(
        model=cast(UpliftEstimator, final_model),
        train_ids=train[ID_COLUMN],
        feature_columns=feature_columns,
        test_path=test_path,
        bootstrap_replicates=bootstrap_replicates,
        send_fraction=send_fraction,
    )

    print("[5/5] S-learner 결과를 별도 출력 폴더에 저장합니다.")
    paths = save_results(
        output_dir=output_dir,
        validation_report=validation_report,
        test_report=test_report,
        qini_curve_report=qini_curve,
        qini_metrics_report=qini_metrics,
        customer_scores=customer_scores,
        preprocessing_log=preprocessing_log,
        final_model=final_model,
        selected_model_name=selected_model_name,
        feature_columns=feature_columns,
        training_rows=len(train),
        validation_selection_score=float(
            validation_report.iloc[0]["mean_uplift_for_selection"]
        ),
    )
    for name, path in paths.items():
        print(f"  {name}: {path}")

    print("\nS-learner 내부 검증 (uplift는 퍼센트포인트):")
    validation_display = validation_report.copy()
    metric_columns = [
        "uplift_at_10pct",
        "uplift_at_20pct",
        "uplift_at_30pct",
        "uplift_at_50pct",
        "mean_uplift_for_selection",
    ]
    validation_display[metric_columns] *= 100
    print(validation_display.round(2).to_string(index=False))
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
                "incremental_purchases_gain_vs_random",
            ]
        ].to_string(index=False)
    )
    print("\nQini/AUUC 순위 지표:")
    print(
        qini_metrics.sort_values(
            "qini_coefficient",
            ascending=False,
        ).to_string(index=False)
    )
    return {
        "train": train,
        "train_features": features,
        "train_treatment": treatment,
        "train_target": target,
        "feature_columns": feature_columns,
        "validation_report": validation_report,
        "selected_model_name": selected_model_name,
        "final_model": final_model,
        "preprocessing_log": preprocessing_log,
        "test_report": test_report,
        "customer_scores": customer_scores,
        "qini_curve_report": qini_curve,
        "qini_metrics_report": qini_metrics,
        "saved_paths": paths,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="S-learner uplift 모델을 학습하고 테스트 데이터에서 평가합니다."
    )
    parser.add_argument("--train", type=Path, default=TRAIN_PATH, help="학습 parquet 경로")
    parser.add_argument("--test", type=Path, default=TEST_PATH, help="평가 parquet 경로")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="S-learner 산출물을 저장할 전용 폴더",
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
