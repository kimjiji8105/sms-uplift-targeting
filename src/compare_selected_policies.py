"""고정된 T-/S-learner 모델의 상위 10% 정책을 무작위 선별과 비교한다.

실행 예:
    python -m src.compare_selected_policies
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.s_learner import (
    OUTPUT_DIR as S_LEARNER_OUTPUT_DIR,
    predict_uplift_from_artifact as predict_s_learner_uplift,
)
from src.uplift_model import (
    ID_COLUMN,
    ROOT,
    SEED,
    TARGET_COLUMN,
    TEST_PATH,
    TREATMENT_COLUMN,
    TRAIN_PATH,
    _mean_uplift,
    _prepare_features,
    _rank_order,
    _top_count,
    _validate_binary_column,
    load_training_data,
    predict_uplift_from_artifact as predict_t_learner_uplift,
)


T_LEARNER_MODEL_PATH = ROOT / "data" / "processed" / "uplift_model.joblib"
S_LEARNER_MODEL_PATH = S_LEARNER_OUTPUT_DIR / "s_learner_model.joblib"
OUTPUT_DIR = ROOT / "data" / "processed" / "selected_policy_comparison"
FIGURE_PATH = ROOT / "figures" / "selected_policy_comparison.png"
FEATURE_COUNT = 18
SEND_SHARE = 0.10
BOOTSTRAP_REPLICATES = 300
RANDOM_SELECTION_DRAWS = 1000

MODEL_CASES = {
    "t_learner_causal_forest": "T-learner (Causal Forest)",
    "s_learner_random_forest": "S-learner (Random Forest)",
}


def load_model_artifacts(
    t_model_path: Path = T_LEARNER_MODEL_PATH,
    s_model_path: Path = S_LEARNER_MODEL_PATH,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """요청된 모델 형식과 18개 특성이 저장된 아티팩트인지 확인한다."""
    for model_path in (t_model_path, s_model_path):
        if not model_path.exists():
            raise FileNotFoundError(
                f"저장된 모델을 찾을 수 없습니다: {model_path}. "
                "먼저 T-learner와 S-learner 학습을 실행하세요."
            )

    t_artifact = joblib.load(t_model_path)
    s_artifact = joblib.load(s_model_path)
    if not isinstance(t_artifact, dict) or not isinstance(s_artifact, dict):
        raise ValueError("저장된 모델 아티팩트는 메타데이터 사전이어야 합니다.")
    if t_artifact.get("model_type") != "causal_forest":
        raise ValueError(
            "T-learner 비교 모델 파일의 model_type이 causal_forest가 아닙니다."
        )
    if t_artifact.get("model_name") != "causal_forest":
        raise ValueError("T-learner 모델 파일에 causal_forest 선택 정보가 없습니다.")
    if s_artifact.get("model_type") != "s_learner":
        raise ValueError("S-learner 비교 모델 파일의 model_type이 s_learner가 아닙니다.")
    if s_artifact.get("model_name") != "random_forest":
        raise ValueError("S-learner 모델 파일에 random_forest 선택 정보가 없습니다.")

    t_columns = list(t_artifact.get("feature_columns", []))
    s_columns = list(s_artifact.get("feature_columns", []))
    if len(t_columns) != FEATURE_COUNT or len(s_columns) != FEATURE_COUNT:
        raise ValueError(
            f"두 모델 모두 {FEATURE_COUNT}개 특성을 사용해야 합니다. "
            f"현재 특성 수: T={len(t_columns)}, S={len(s_columns)}"
        )
    if t_columns != s_columns:
        raise ValueError("T-learner와 S-learner의 특성 및 순서가 서로 다릅니다.")
    return t_artifact, s_artifact, t_columns


def load_test_data(
    train_ids: pd.Series,
    feature_columns: list[str],
    test_path: Path = TEST_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """두 모델이 공유하는 고정 테스트 고객과 실제 발송·구매 결과를 불러온다."""
    if not test_path.exists():
        raise FileNotFoundError(f"테스트 데이터 파일을 찾을 수 없습니다: {test_path}")

    test = pd.read_parquet(test_path)
    required = {ID_COLUMN, TREATMENT_COLUMN, TARGET_COLUMN}
    missing = required.difference(test.columns)
    if missing:
        raise ValueError(f"테스트 데이터에 필수 열이 없습니다: {sorted(missing)}")
    if test[ID_COLUMN].isna().any() or test[ID_COLUMN].duplicated().any():
        raise ValueError(f"테스트 데이터의 {ID_COLUMN} 값은 결측 없이 고유해야 합니다.")
    if set(train_ids).intersection(test[ID_COLUMN]):
        raise ValueError("학습 데이터와 테스트 데이터에 같은 고객 ID가 있습니다.")

    treatment = _validate_binary_column(test[TREATMENT_COLUMN], TREATMENT_COLUMN)
    target = _validate_binary_column(test[TARGET_COLUMN], TARGET_COLUMN)
    features = _prepare_features(test, feature_columns)
    return test, features, treatment, target


def predict_model_scores(
    t_artifact: dict[str, Any],
    s_artifact: dict[str, Any],
    test_features: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """저장된 두 모델로 같은 테스트 고객의 uplift 점수를 계산한다."""
    scores = {
        "t_learner_causal_forest": predict_t_learner_uplift(
            t_artifact,
            test_features,
        ),
        "s_learner_random_forest": predict_s_learner_uplift(
            s_artifact,
            test_features,
        ),
    }
    for case_name, case_scores in scores.items():
        if case_scores.shape != (len(test_features),):
            raise ValueError(
                f"{case_name} 점수와 테스트 고객 수가 일치하지 않습니다: "
                f"{case_scores.shape}"
            )
        if not np.isfinite(case_scores).all():
            raise ValueError(f"{case_name} 예측 점수에 결측 또는 무한대가 있습니다.")
    return scores


def _selected_policy_metrics(
    target: np.ndarray,
    treatment: np.ndarray,
    selected_positions: np.ndarray,
) -> dict[str, float]:
    selected_target = target[selected_positions]
    selected_treatment = treatment[selected_positions]
    treated = selected_treatment == 1
    control = selected_treatment == 0
    if not treated.any() or not control.any():
        raise ValueError(
            "선택 고객 집합에 발송군과 미발송군이 모두 있어야 uplift를 계산할 수 있습니다."
        )
    return {
        "treated_purchase_rate": float(selected_target[treated].mean()),
        "control_purchase_rate": float(selected_target[control].mean()),
        "uplift": _mean_uplift(selected_target, selected_treatment),
    }


def _percentile_interval(values: list[float] | np.ndarray) -> tuple[float, float]:
    lower, upper = np.percentile(values, [2.5, 97.5])
    return float(lower), float(upper)


def compare_policies(
    target: np.ndarray,
    treatment: np.ndarray,
    model_scores: dict[str, np.ndarray],
    send_share: float = SEND_SHARE,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    random_selection_draws: int = RANDOM_SELECTION_DRAWS,
    seed: int = SEED,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    """두 모델의 상위 정책과 반복 무작위 선별의 uplift를 비교한다."""
    if len(target) == 0 or len(target) != len(treatment):
        raise ValueError("결과와 발송 여부는 같은 길이의 비어 있지 않은 배열이어야 합니다.")
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates는 1 이상이어야 합니다.")
    if random_selection_draws < 1:
        raise ValueError("random_selection_draws는 1 이상이어야 합니다.")

    target_values = _validate_binary_column(pd.Series(target), TARGET_COLUMN)
    treatment_values = _validate_binary_column(
        pd.Series(treatment),
        TREATMENT_COLUMN,
    )
    if set(np.unique(treatment_values)) != {0, 1}:
        raise ValueError("테스트 데이터에 발송군과 미발송군이 모두 필요합니다.")
    if not model_scores:
        raise ValueError("비교할 모델 점수가 없습니다.")
    for case_name, scores in model_scores.items():
        if len(scores) != len(target_values):
            raise ValueError(f"{case_name} 점수 길이가 테스트 결과와 다릅니다.")
        if not np.isfinite(scores).all():
            raise ValueError(f"{case_name} 점수에 결측 또는 무한대가 있습니다.")

    customer_count = len(target_values)
    selected_count = _top_count(customer_count, send_share)
    rng = np.random.default_rng(seed)
    point_metrics: dict[str, dict[str, float]] = {}
    ranked_positions_by_model: dict[str, np.ndarray] = {}

    for case_name, scores in model_scores.items():
        if np.asarray(scores).shape != target_values.shape:
            raise ValueError(f"{case_name} 점수 형태가 테스트 결과와 다릅니다.")
        order = _rank_order(scores, rng)
        selected_positions = order[:selected_count]
        ranked_positions_by_model[case_name] = order
        point_metrics[case_name] = _selected_policy_metrics(
            target_values,
            treatment_values,
            selected_positions,
        )

    random_uplift_samples: list[float] = []
    random_treated_rates: list[float] = []
    random_control_rates: list[float] = []
    random_example = rng.choice(customer_count, size=selected_count, replace=False)
    for draw_index in range(random_selection_draws):
        positions = (
            random_example
            if draw_index == 0
            else rng.choice(customer_count, size=selected_count, replace=False)
        )
        metrics = _selected_policy_metrics(
            target_values,
            treatment_values,
            positions,
        )
        random_uplift_samples.append(metrics["uplift"])
        random_treated_rates.append(metrics["treated_purchase_rate"])
        random_control_rates.append(metrics["control_purchase_rate"])

    random_mean_uplift = float(np.mean(random_uplift_samples))
    random_point_metrics = {
        "treated_purchase_rate": float(np.mean(random_treated_rates)),
        "control_purchase_rate": float(np.mean(random_control_rates)),
        "uplift": random_mean_uplift,
    }

    arm_positions = {
        value: np.flatnonzero(treatment_values == value) for value in (0, 1)
    }
    if any(len(positions) == 0 for positions in arm_positions.values()):
        raise ValueError("부트스트랩을 위해 발송군과 미발송군이 모두 필요합니다.")

    bootstrap_uplifts: dict[str, list[float]] = {
        case_name: [] for case_name in model_scores
    }
    bootstrap_gains: dict[str, list[float]] = {
        case_name: [] for case_name in model_scores
    }
    bootstrap_random_uplift: list[float] = []

    for _ in range(bootstrap_replicates):
        bootstrap_positions = np.concatenate(
            [
                rng.choice(
                    arm_positions[value],
                    size=len(arm_positions[value]),
                    replace=True,
                )
                for value in (0, 1)
            ]
        )
        bootstrap_target = target_values[bootstrap_positions]
        bootstrap_treatment = treatment_values[bootstrap_positions]
        random_positions = rng.choice(
            customer_count,
            size=selected_count,
            replace=False,
        )
        random_uplift = _selected_policy_metrics(
            bootstrap_target,
            bootstrap_treatment,
            random_positions,
        )["uplift"]
        bootstrap_random_uplift.append(random_uplift)

        for case_name, scores in model_scores.items():
            bootstrap_scores = scores[bootstrap_positions]
            order = _rank_order(bootstrap_scores, rng)
            selected_positions = order[:selected_count]
            model_uplift = _selected_policy_metrics(
                bootstrap_target,
                bootstrap_treatment,
                selected_positions,
            )["uplift"]
            bootstrap_uplifts[case_name].append(model_uplift)
            bootstrap_gains[case_name].append(model_uplift - random_uplift)

    report_records: list[dict[str, Any]] = []
    for case_name, metrics in point_metrics.items():
        uplift_lower, uplift_upper = _percentile_interval(
            bootstrap_uplifts[case_name]
        )
        gain_lower, gain_upper = _percentile_interval(bootstrap_gains[case_name])
        report_records.append(
            {
                "case": case_name,
                "display_name": MODEL_CASES.get(case_name, case_name),
                "selected_customers": selected_count,
                "treated_purchase_rate_pct": metrics["treated_purchase_rate"] * 100,
                "control_purchase_rate_pct": metrics["control_purchase_rate"] * 100,
                "uplift_pp": metrics["uplift"] * 100,
                "uplift_ci_lower_pp": uplift_lower * 100,
                "uplift_ci_upper_pp": uplift_upper * 100,
                "incremental_purchases_est": selected_count * metrics["uplift"],
                "gain_vs_random_selection_pp": (
                    metrics["uplift"] - random_mean_uplift
                )
                * 100,
                "gain_vs_random_selection_ci_lower_pp": gain_lower * 100,
                "gain_vs_random_selection_ci_upper_pp": gain_upper * 100,
                "incremental_purchase_gain_vs_random_selection": (
                    selected_count * (metrics["uplift"] - random_mean_uplift)
                ),
                "incremental_purchase_gain_ci_lower": selected_count * gain_lower,
                "incremental_purchase_gain_ci_upper": selected_count * gain_upper,
                "random_selection_draw_lower_pp": np.nan,
                "random_selection_draw_upper_pp": np.nan,
            }
        )

    random_uplift_lower, random_uplift_upper = _percentile_interval(
        bootstrap_random_uplift
    )
    random_draw_lower, random_draw_upper = _percentile_interval(random_uplift_samples)
    report_records.append(
        {
            "case": "random_selection",
            "display_name": "Random selection (mean of draws)",
            "selected_customers": selected_count,
            "treated_purchase_rate_pct": random_point_metrics[
                "treated_purchase_rate"
            ]
            * 100,
            "control_purchase_rate_pct": random_point_metrics[
                "control_purchase_rate"
            ]
            * 100,
            "uplift_pp": random_mean_uplift * 100,
            "uplift_ci_lower_pp": random_uplift_lower * 100,
            "uplift_ci_upper_pp": random_uplift_upper * 100,
            "incremental_purchases_est": selected_count * random_mean_uplift,
            "gain_vs_random_selection_pp": 0.0,
            "gain_vs_random_selection_ci_lower_pp": 0.0,
            "gain_vs_random_selection_ci_upper_pp": 0.0,
            "incremental_purchase_gain_vs_random_selection": 0.0,
            "incremental_purchase_gain_ci_lower": 0.0,
            "incremental_purchase_gain_ci_upper": 0.0,
            "random_selection_draw_lower_pp": random_draw_lower * 100,
            "random_selection_draw_upper_pp": random_draw_upper * 100,
        }
    )

    return (
        pd.DataFrame.from_records(report_records),
        random_example,
        ranked_positions_by_model,
    )


def build_customer_policy_scores(
    customer_ids: pd.Series,
    model_scores: dict[str, np.ndarray],
    selected_count: int,
    random_example: np.ndarray,
    ranked_positions_by_model: dict[str, np.ndarray],
) -> pd.DataFrame:
    """고객별 모델 순위와 무작위 선별 1회 예시를 결과에서 확인할 수 있게 만든다."""
    if len(customer_ids) == 0 or customer_ids.isna().any():
        raise ValueError("고객 ID에는 결측이 없는 비어 있지 않은 값이 필요합니다.")
    if customer_ids.duplicated().any():
        raise ValueError("고객 ID는 테스트 데이터에서 고유해야 합니다.")
    if set(ranked_positions_by_model) != set(model_scores):
        raise ValueError("정책 순위와 모델 점수의 모델 이름이 일치하지 않습니다.")
    for case_name, scores in model_scores.items():
        if np.asarray(scores).shape != (len(customer_ids),):
            raise ValueError(f"{case_name} 점수 길이와 고객 ID 수가 다릅니다.")
        if not np.isfinite(scores).all():
            raise ValueError(f"{case_name} 점수에 결측 또는 무한대가 있습니다.")
        order = ranked_positions_by_model[case_name]
        if (
            order.shape != (len(customer_ids),)
            or not np.issubdtype(order.dtype, np.integer)
            or not np.array_equal(np.sort(order), np.arange(len(customer_ids)))
        ):
            raise ValueError(f"{case_name} 정책 순위가 고객 인덱스의 순열이 아닙니다.")
    if selected_count < 1 or selected_count > len(customer_ids):
        raise ValueError("선택 고객 수가 테스트 고객 수 범위를 벗어났습니다.")
    if (
        random_example.shape != (selected_count,)
        or not np.issubdtype(random_example.dtype, np.integer)
        or np.any(random_example < 0)
        or np.any(random_example >= len(customer_ids))
        or len(np.unique(random_example)) != selected_count
    ):
        raise ValueError("무작위 예시 선택 수가 지정된 발송 고객 수와 다릅니다.")

    result = pd.DataFrame({ID_COLUMN: customer_ids.to_numpy()})
    for case_name, scores in model_scores.items():
        ranks = np.empty(len(scores), dtype=np.int64)
        order = ranked_positions_by_model[case_name]
        ranks[order] = np.arange(1, len(scores) + 1)
        prefix = case_name
        result[f"{prefix}_predicted_uplift"] = scores
        result[f"{prefix}_rank"] = ranks
        result[f"{prefix}_selected"] = ranks <= selected_count

    random_selected = np.zeros(len(customer_ids), dtype=bool)
    random_selected[random_example] = True
    result["random_selection_example"] = random_selected
    return result.sort_values(
        "t_learner_causal_forest_rank",
        kind="stable",
    ).reset_index(drop=True)


def save_results(
    output_dir: Path,
    comparison: pd.DataFrame,
    customer_scores: pd.DataFrame,
    metadata: dict[str, Any],
) -> dict[str, Path]:
    """비교표·고객 선별표·그래프·실행 설정을 새 폴더에 저장한다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = FIGURE_PATH
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    paths = {
        "comparison": output_dir / "policy_comparison.csv",
        "customer_scores": output_dir / "selected_customer_policies.csv",
        "metadata": output_dir / "run_metadata.json",
        "figure": figure_path,
    }
    comparison.to_csv(paths["comparison"], index=False, encoding="utf-8-sig")
    customer_scores.to_csv(
        paths["customer_scores"],
        index=False,
        encoding="utf-8-sig",
    )
    paths["metadata"].write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    plot_comparison(
        comparison,
        paths["figure"],
        float(metadata.get("send_share", SEND_SHARE)),
    )
    return paths


def plot_comparison(
    comparison: pd.DataFrame,
    figure_path: Path = FIGURE_PATH,
    send_share: float = SEND_SHARE,
) -> None:
    """상위 10% uplift와 무작위 선별 대비 추정 구매 차이를 그린다."""
    import matplotlib.pyplot as plt

    labels = comparison["display_name"].tolist()
    x = np.arange(len(comparison))
    uplift = comparison["uplift_pp"].to_numpy()
    uplift_error = np.vstack(
        (
            uplift - comparison["uplift_ci_lower_pp"].to_numpy(),
            comparison["uplift_ci_upper_pp"].to_numpy() - uplift,
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(x, uplift, yerr=uplift_error, capsize=5, color="#4472C4")
    axes[0].set(
        title=f"Top-{send_share:.0%} policy uplift",
        ylabel="Uplift (percentage points)",
    )
    gains = comparison["incremental_purchase_gain_vs_random_selection"].to_numpy()
    gain_lower = comparison["incremental_purchase_gain_ci_lower"].to_numpy()
    gain_upper = comparison["incremental_purchase_gain_ci_upper"].to_numpy()
    gain_error = np.vstack((gains - gain_lower, gain_upper - gains))
    axes[1].bar(x, gains, yerr=gain_error, capsize=5, color="#70AD47")
    axes[1].axhline(0, color="gray", linestyle="--", linewidth=1)
    axes[1].set(
        title="Estimated purchases gained vs random selection",
        ylabel="Incremental purchases",
    )
    for axis in axes:
        axis.set_xticks(x, labels, rotation=12, ha="right")
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_comparison(
    t_model_path: Path = T_LEARNER_MODEL_PATH,
    s_model_path: Path = S_LEARNER_MODEL_PATH,
    train_path: Path = TRAIN_PATH,
    test_path: Path = TEST_PATH,
    output_dir: Path = OUTPUT_DIR,
    send_share: float = SEND_SHARE,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    random_selection_draws: int = RANDOM_SELECTION_DRAWS,
    seed: int = SEED,
) -> dict[str, Any]:
    """저장된 두 모델을 같은 테스트 집합에서 비교하고 결과를 저장한다."""
    if not 0 < send_share <= 1:
        raise ValueError("send_share는 0보다 크고 1 이하여야 합니다.")
    train, _, _, _, train_feature_columns = load_training_data(train_path)
    t_artifact, s_artifact, feature_columns = load_model_artifacts(
        t_model_path,
        s_model_path,
    )
    if train_feature_columns != feature_columns:
        raise ValueError("저장된 두 모델의 특성이 현재 학습 분할과 일치하지 않습니다.")

    test, test_features, treatment, target = load_test_data(
        train[ID_COLUMN],
        feature_columns,
        test_path,
    )
    model_scores = predict_model_scores(
        t_artifact,
        s_artifact,
        test_features,
    )
    comparison, random_example, ranked_positions_by_model = compare_policies(
        target=target,
        treatment=treatment,
        model_scores=model_scores,
        send_share=send_share,
        bootstrap_replicates=bootstrap_replicates,
        random_selection_draws=random_selection_draws,
        seed=seed,
    )
    selected_count = _top_count(len(test), send_share)
    customer_scores = build_customer_policy_scores(
        test[ID_COLUMN],
        model_scores,
        selected_count,
        random_example,
        ranked_positions_by_model,
    )
    metadata = {
        "t_learner_model_type": t_artifact["model_type"],
        "t_learner_model_name": t_artifact["model_name"],
        "s_learner_model_type": s_artifact["model_type"],
        "s_learner_model_name": s_artifact["model_name"],
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "send_share": send_share,
        "selected_customers": selected_count,
        "bootstrap_replicates": bootstrap_replicates,
        "random_selection_draws": random_selection_draws,
        "seed": seed,
        "random_selection_point": (
            f"mean uplift from repeated uniform {send_share:.1%}-customer selections"
        ),
    }
    paths = save_results(output_dir, comparison, customer_scores, metadata)

    print("동일 테스트 집합에서 발송 상위 정책을 비교합니다.")
    print(f"테스트 고객: {len(test):,}명; 발송 대상: {selected_count:,}명 ({send_share:.0%})")
    print(f"특성 수: {len(feature_columns)}")
    print(comparison.round(3).to_string(index=False))
    for name, path in paths.items():
        print(f"{name}: {path}")
    return {
        "comparison": comparison,
        "customer_scores": customer_scores,
        "model_scores": model_scores,
        "test": test,
        "test_features": test_features,
        "treatment": treatment,
        "target": target,
        "feature_columns": feature_columns,
        "metadata": metadata,
        "saved_paths": paths,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="T-/S-learner의 고정 10% 선별을 무작위 고객 선별과 비교합니다."
    )
    parser.add_argument("--t-model", type=Path, default=T_LEARNER_MODEL_PATH)
    parser.add_argument("--s-model", type=Path, default=S_LEARNER_MODEL_PATH)
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--test", type=Path, default=TEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--send-share", type=float, default=SEND_SHARE)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--random-selection-draws", type=int, default=RANDOM_SELECTION_DRAWS)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_comparison(
        t_model_path=args.t_model,
        s_model_path=args.s_model,
        train_path=args.train,
        test_path=args.test,
        output_dir=args.output_dir,
        send_share=args.send_share,
        bootstrap_replicates=args.bootstrap_replicates,
        random_selection_draws=args.random_selection_draws,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
