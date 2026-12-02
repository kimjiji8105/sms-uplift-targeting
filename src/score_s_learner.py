"""저장된 S-learner Random Forest로 문자 발송 대상 고객을 점수화한다.

실행 예:
    python -m src.score_s_learner --input data/processed/test_v1.parquet
    python -m src.score_s_learner --input customers.parquet --send-fraction 0.2
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S_LEARNER_OUTPUT_DIR = ROOT / "data" / "processed" / "s_learner"
TEST_PATH = ROOT / "data" / "processed" / "test_v1.parquet"

ID_COLUMN = "client_id"
TREATMENT_COLUMN = "treatment_flg"
TARGET_COLUMN = "target"
EXCLUDED_FEATURES = {ID_COLUMN, TREATMENT_COLUMN, TARGET_COLUMN}
SEED = 42


MODEL_PATH = S_LEARNER_OUTPUT_DIR / "s_learner_model.joblib"
OUTPUT_PATH = S_LEARNER_OUTPUT_DIR / "campaign_recommendations.csv"
DEFAULT_SEND_FRACTION = 0.10


def _read_customers(input_path: Path) -> pd.DataFrame:
    if not input_path.is_file():
        raise FileNotFoundError(f"고객 입력 파일을 찾을 수 없습니다: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        customers = pd.read_csv(input_path)
    elif suffix == ".parquet":
        customers = pd.read_parquet(input_path)
    else:
        raise ValueError("고객 입력 파일은 .csv 또는 .parquet 형식이어야 합니다.")

    if customers.empty:
        raise ValueError("고객 입력 파일에 점수화할 행이 없습니다.")
    return customers


def _validate_artifact(artifact: Any) -> tuple[dict[str, Any], list[str]]:
    if not isinstance(artifact, dict):
        raise ValueError("저장된 모델 파일의 형식이 올바르지 않습니다.")
    if artifact.get("model_type") != "s_learner":
        raise ValueError("저장된 모델이 S-learner 모델이 아닙니다.")
    if artifact.get("model_name") != "random_forest":
        raise ValueError(
            "저장된 S-learner 모델이 Random Forest가 아닙니다. "
            "Random Forest 모델 아티팩트를 지정하세요."
        )

    feature_columns = artifact.get("feature_columns")
    if (
        not isinstance(feature_columns, list)
        or not feature_columns
        or not all(isinstance(column, str) for column in feature_columns)
    ):
        raise ValueError("모델 아티팩트의 feature_columns가 올바르지 않습니다.")
    excluded_features = EXCLUDED_FEATURES.intersection(feature_columns)
    if excluded_features:
        raise ValueError(
            f"ID·발송 여부·결과 열은 모델 특성에 포함될 수 없습니다: "
            f"{sorted(excluded_features)}"
        )
    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("모델 아티팩트에 중복된 feature_columns가 있습니다.")
    if "model" not in artifact:
        raise ValueError("모델 아티팩트에 학습된 파이프라인이 없습니다.")
    return artifact, feature_columns


def _predict_uplift(
    artifact: dict[str, Any],
    customers: pd.DataFrame,
    feature_columns: list[str],
) -> np.ndarray:
    features = customers.loc[:, feature_columns].copy()
    numeric_columns = features.select_dtypes(include=["number"]).columns
    features.loc[:, numeric_columns] = features.loc[:, numeric_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    without_sms = features.copy()
    without_sms[TREATMENT_COLUMN] = np.zeros(len(features), dtype=np.int8)
    with_sms = features.copy()
    with_sms[TREATMENT_COLUMN] = np.ones(len(features), dtype=np.int8)

    pipeline = artifact["model"]
    classifier = pipeline.named_steps["model"]
    positive_positions = np.flatnonzero(classifier.classes_ == 1)
    if positive_positions.size != 1:
        raise ValueError("학습된 분류기에서 target=1 클래스를 찾을 수 없습니다.")
    positive_position = positive_positions[0]
    return pipeline.predict_proba(with_sms)[:, positive_position] - pipeline.predict_proba(
        without_sms
    )[:, positive_position]


def _rank_order(scores: np.ndarray) -> np.ndarray:
    if not np.isfinite(scores).all():
        raise ValueError("고객 uplift 점수에 결측 또는 무한대 값이 있습니다.")
    tie_breaker = np.random.default_rng(SEED).random(len(scores))
    return np.lexsort((tie_breaker, -scores))


def _top_count(total: int, share: float) -> int:
    return min(total, max(1, int(np.ceil(total * share))))


def score_customers(
    customers: pd.DataFrame,
    artifact: dict[str, Any],
    send_fraction: float = DEFAULT_SEND_FRACTION,
) -> pd.DataFrame:
    """고객별 uplift를 계산하고 발송 추천 고객부터 정렬해 반환한다."""
    if not 0 < send_fraction <= 1:
        raise ValueError("발송 비율은 0보다 크고 1 이하여야 합니다.")
    if customers.empty:
        raise ValueError("점수화할 고객이 없습니다.")

    validated_artifact, feature_columns = _validate_artifact(artifact)
    if ID_COLUMN not in customers.columns:
        raise ValueError(f"고객 입력에 식별 열이 필요합니다: {ID_COLUMN}")
    if customers[ID_COLUMN].isna().any():
        raise ValueError(f"고객 입력의 {ID_COLUMN} 열에 결측값이 있습니다.")
    if customers[ID_COLUMN].duplicated().any():
        raise ValueError(f"고객 입력의 {ID_COLUMN} 값은 고유해야 합니다.")

    missing_features = set(feature_columns).difference(customers.columns)
    if missing_features:
        raise ValueError(
            f"고객 입력에 모델 특성 열이 없습니다: {sorted(missing_features)}"
        )

    scores = np.asarray(
        _predict_uplift(validated_artifact, customers, feature_columns),
        dtype=float,
    )
    if scores.shape != (len(customers),):
        raise ValueError("모델의 uplift 점수 개수가 입력 고객 수와 다릅니다.")
    if not np.isfinite(scores).all():
        raise ValueError("모델이 결측 또는 무한대 uplift 점수를 반환했습니다.")

    order = _rank_order(scores)
    selected_count = _top_count(len(customers), send_fraction)
    ranks = np.empty(len(customers), dtype=np.int64)
    ranks[order] = np.arange(1, len(customers) + 1)
    recommended = np.zeros(len(customers), dtype=bool)
    recommended[order[:selected_count]] = True

    result = pd.DataFrame(
        {
            ID_COLUMN: customers[ID_COLUMN].to_numpy(),
            "predicted_uplift": scores,
            "predicted_uplift_pp": scores * 100,
            "rank": ranks,
            "send_recommended": recommended,
        }
    )
    return result.iloc[order].reset_index(drop=True)


def run(
    input_path: Path = TEST_PATH,
    model_path: Path = MODEL_PATH,
    output_path: Path = OUTPUT_PATH,
    send_fraction: float = DEFAULT_SEND_FRACTION,
) -> pd.DataFrame:
    """저장된 모델로 고객을 점수화하고 발송 추천 CSV를 저장한다."""
    if not 0 < send_fraction <= 1:
        raise ValueError("발송 비율은 0보다 크고 1 이하여야 합니다.")
    if not model_path.is_file():
        raise FileNotFoundError(f"S-learner 모델 파일을 찾을 수 없습니다: {model_path}")
    if output_path.resolve() in {input_path.resolve(), model_path.resolve()}:
        raise ValueError("출력 경로는 입력 파일 및 모델 파일과 달라야 합니다.")
    if output_path.suffix.lower() != ".csv":
        raise ValueError("출력 파일은 .csv 형식이어야 합니다.")

    artifact, _ = _validate_artifact(joblib.load(model_path))
    customers = _read_customers(input_path)
    recommendations = score_customers(customers, artifact, send_fraction)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    recommendations.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"점수화 고객 수: {len(recommendations):,}")
    print(f"발송 추천 고객 수: {int(recommendations['send_recommended'].sum()):,}")
    print(f"결과 파일: {output_path}")
    return recommendations


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="S-learner Random Forest로 문자 발송 대상 고객을 선정합니다."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=TEST_PATH,
        help="client_id와 학습 당시 특성 열을 포함한 고객 CSV/Parquet",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help="학습된 S-learner Random Forest 모델 파일",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="발송 우선순위 CSV 출력 경로",
    )
    parser.add_argument(
        "--send-fraction",
        type=float,
        default=DEFAULT_SEND_FRACTION,
        help="발송 추천 비율 (기본값: 0.1)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run(
        input_path=args.input,
        model_path=args.model,
        output_path=args.output,
        send_fraction=args.send_fraction,
    )


if __name__ == "__main__":
    main()
