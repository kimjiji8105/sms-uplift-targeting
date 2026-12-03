"""18개 전체 특성과 RQ2 유의 특성 7개의 uplift 모델 비교."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from .uplift_model import (
    OUTPUT_DIR,
    SEED,
    TEST_PATH,
    TRAIN_PATH,
    UpliftEstimator,
    _fitted_model_components,
    build_preprocessing_log,
    compare_candidate_models,
    evaluate_test_data,
    fit_selected_model,
    load_training_data,
)


FEATURE_SET_LABELS = {
    "all_18_features": "전체 18개 특성",
    "rq2_significant_7": "RQ2 유의 7개 특성",
}
SIGNIFICANT_FEATURES = {
    "구매횟수",
    "나이",
    "최근30일구매금액",
    "포인트사용비율",
    "평균구매금액",
    "가입기간",
    "주류비중",
}
BASELINE_METHODS = {
    "purchase_history": "구매 이력 많은 순",
    "low_purchase_count_rule": "구매횟수 적은 순",
}
FIGURE_PATH = TRAIN_PATH.parents[2] / "figures" / "uplift_feature_set_comparison.png"
DEFAULT_OUTPUT_DIR = OUTPUT_DIR / "feature_set_comparison"


def _configure_korean_font() -> None:
    preferred_fonts = {
        "Windows": ("Malgun Gothic",),
        "Darwin": ("AppleGothic",),
    }
    fallback_fonts = ("Noto Sans CJK KR", "NanumGothic")
    installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font_name in (*preferred_fonts.get(platform.system(), ()), *fallback_fonts):
        if font_name in installed_fonts:
            plt.rcParams["font.family"] = font_name
            break
    plt.rcParams["axes.unicode_minus"] = False


def _plot_comparison(
    policy_report: pd.DataFrame,
    qini_curve_report: pd.DataFrame,
    figure_path: Path,
) -> None:
    """정책 성능과 Qini 곡선을 함께 그려 파일로 저장한다."""
    _configure_korean_font()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))

    for feature_set, label in FEATURE_SET_LABELS.items():
        rows = policy_report.loc[
            (policy_report["feature_set"] == feature_set)
            & (policy_report["method"] == "uplift_model")
        ].sort_values("send_share")
        send_percent = rows["send_share"] * 100
        uplift_error = np.vstack(
            (
                rows["uplift_pp"] - rows["uplift_ci_lower_pp"],
                rows["uplift_ci_upper_pp"] - rows["uplift_pp"],
            )
        )
        gain_error = np.vstack(
            (
                rows["incremental_purchases_gain_vs_random"]
                - rows["incremental_purchases_gain_ci_lower"],
                rows["incremental_purchases_gain_ci_upper"]
                - rows["incremental_purchases_gain_vs_random"],
            )
        )
        axes[0].errorbar(
            send_percent,
            rows["uplift_pp"],
            yerr=uplift_error,
            marker="o",
            capsize=3,
            label=label,
        )
        axes[1].errorbar(
            send_percent,
            rows["incremental_purchases_gain_vs_random"],
            yerr=gain_error,
            marker="o",
            capsize=3,
            label=label,
        )

    baseline_rows = policy_report.loc[
        (policy_report["feature_set"] == "all_18_features")
        & policy_report["method"].isin(BASELINE_METHODS)
    ]
    for method, label in BASELINE_METHODS.items():
        rows = baseline_rows.loc[baseline_rows["method"] == method].sort_values(
            "send_share"
        )
        send_percent = rows["send_share"] * 100
        uplift_error = np.vstack(
            (
                rows["uplift_pp"] - rows["uplift_ci_lower_pp"],
                rows["uplift_ci_upper_pp"] - rows["uplift_pp"],
            )
        )
        gain_error = np.vstack(
            (
                rows["incremental_purchases_gain_vs_random"]
                - rows["incremental_purchases_gain_ci_lower"],
                rows["incremental_purchases_gain_ci_upper"]
                - rows["incremental_purchases_gain_vs_random"],
            )
        )
        axes[0].errorbar(
            send_percent,
            rows["uplift_pp"],
            yerr=uplift_error,
            marker="o",
            capsize=3,
            label=label,
        )
        axes[1].errorbar(
            send_percent,
            rows["incremental_purchases_gain_vs_random"],
            yerr=gain_error,
            marker="o",
            capsize=3,
            label=label,
        )

    axes[0].axhline(0, color="gray", linewidth=1, linestyle="--")
    axes[0].set(
        title="발송 비율별 uplift",
        xlabel="상위 발송 비율 (%)",
        ylabel="uplift (퍼센트포인트)",
    )
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    axes[1].axhline(0, color="gray", linewidth=1, linestyle="--")
    axes[1].set(
        title="무작위 대비 추가 구매 추정치",
        xlabel="상위 발송 비율 (%)",
        ylabel="추가 구매 추정 수 (명)",
    )
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()

    qini_labels = {
        "all_18_features": "전체 18개 특성",
        "rq2_significant_7": "RQ2 유의 7개 특성",
    }
    for feature_set, label in qini_labels.items():
        rows = qini_curve_report.loc[
            (qini_curve_report["feature_set"] == feature_set)
            & (qini_curve_report["method"] == "uplift_model")
        ].sort_values("send_share")
        axes[2].plot(
            rows["send_share"] * 100,
            rows["cumulative_incremental_responses"],
            linewidth=2,
            label=label,
        )

    baseline_curve = qini_curve_report.loc[
        (qini_curve_report["feature_set"] == "all_18_features")
        & qini_curve_report["method"].isin(
            ["random_baseline", "purchase_history", "low_purchase_count_rule"]
        )
    ]
    qini_baseline_labels = {
        "random_baseline": "무작위 기준",
        "purchase_history": BASELINE_METHODS["purchase_history"],
        "low_purchase_count_rule": BASELINE_METHODS["low_purchase_count_rule"],
    }
    for method, label in qini_baseline_labels.items():
        rows = baseline_curve.loc[baseline_curve["method"] == method].sort_values(
            "send_share"
        )
        axes[2].plot(
            rows["send_share"] * 100,
            rows["cumulative_incremental_responses"],
            linewidth=1.5,
            linestyle="--" if method == "random_baseline" else ":",
            label=label,
        )

    axes[2].axhline(0, color="gray", linewidth=1, linestyle="--")
    axes[2].set(
        title="Qini 곡선",
        xlabel="점수 상위 발송 고객 비율 (%)",
        ylabel="누적 추가 반응 추정 수 (명)",
        xlim=(0, 100),
    )
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend()

    fig.suptitle("전체 특성 모델과 RQ2 유의 특성 모델 비교")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_comparison(
    train_path: Path = TRAIN_PATH,
    test_path: Path = TEST_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    figure_path: Path = FIGURE_PATH,
    bootstrap_replicates: int = 300,
) -> pd.DataFrame:
    """전체 특성에서 고른 공통 알고리즘으로 두 특성 집합을 비교한다."""
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates는 1 이상이어야 합니다.")

    (
        train,
        all_train_features,
        train_treatment,
        train_target,
        all_feature_columns,
    ) = load_training_data(train_path)
    selected_columns = [
        column for column in all_feature_columns if column in SIGNIFICANT_FEATURES
    ]
    missing_features = SIGNIFICANT_FEATURES.difference(selected_columns)
    if missing_features:
        raise ValueError(f"학습 데이터에 7개 특성이 없습니다: {sorted(missing_features)}")

    feature_sets = {
        "all_18_features": all_train_features,
        "rq2_significant_7": all_train_features.loc[:, selected_columns],
    }
    validation_reports_by_set: dict[str, pd.DataFrame] = {}
    for feature_set, features in feature_sets.items():
        validation_report, _ = compare_candidate_models(
            features,
            train_treatment,
            train_target,
        )
        validation_report.insert(0, "feature_set", feature_set)
        validation_reports_by_set[feature_set] = validation_report

    shared_model_name = str(
        validation_reports_by_set["all_18_features"].iloc[0]["model"]
    )
    validation_reports: list[pd.DataFrame] = []
    policy_reports: list[pd.DataFrame] = []
    qini_curve_reports: list[pd.DataFrame] = []
    qini_metrics_reports: list[pd.DataFrame] = []
    selected_models: dict[str, tuple[UpliftEstimator, str, list[str]]] = {}
    preprocessing_logs: list[pd.DataFrame] = []

    for feature_set, features in feature_sets.items():
        feature_columns = list(features.columns)
        validation_report = validation_reports_by_set[feature_set]
        validation_reports.append(validation_report)
        shared_model_validation = validation_report.loc[
            validation_report["model"] == shared_model_name,
            "mean_uplift_for_selection",
        ]
        if len(shared_model_validation) != 1:
            raise ValueError(
                f"{feature_set} 검증 결과에서 공통 모델 "
                f"{shared_model_name}을 하나로 확인할 수 없습니다."
            )

        model = fit_selected_model(
            features,
            train_treatment,
            train_target,
            shared_model_name,
        )
        preprocessing_logs.append(
            build_preprocessing_log(
                train,
                features,
                train_treatment,
                model,
                shared_model_name,
            ).assign(feature_set=feature_set)
        )
        (
            policy_report,
            _,
            qini_curve_report,
            qini_metrics_report,
        ) = evaluate_test_data(
            model=model,
            train_ids=train["client_id"],
            feature_columns=feature_columns,
            test_path=test_path,
            bootstrap_replicates=bootstrap_replicates,
        )

        policy_reports.append(policy_report.assign(feature_set=feature_set))
        qini_curve_reports.append(
            qini_curve_report.assign(feature_set=feature_set)
        )
        qini_metrics_reports.append(
            qini_metrics_report.assign(feature_set=feature_set)
        )
        selected_models[feature_set] = (
            model,
            shared_model_name,
            feature_columns,
        )

    validation_results = pd.concat(validation_reports, ignore_index=True)
    policy_results = pd.concat(policy_reports, ignore_index=True)
    qini_curve_results = pd.concat(qini_curve_reports, ignore_index=True)
    qini_metrics_results = pd.concat(qini_metrics_reports, ignore_index=True)
    preprocessing_log = pd.concat(
        [report.dropna(axis=1, how="all") for report in preprocessing_logs],
        ignore_index=True,
    )

    summary_records: list[dict[str, Any]] = []
    for feature_set, (_, selected_model_name, feature_columns) in selected_models.items():
        top_10 = policy_results.loc[
            (policy_results["feature_set"] == feature_set)
            & (policy_results["method"] == "uplift_model")
            & np.isclose(policy_results["send_share"], 0.10)
        ].iloc[0]
        top_20 = policy_results.loc[
            (policy_results["feature_set"] == feature_set)
            & (policy_results["method"] == "uplift_model")
            & np.isclose(policy_results["send_share"], 0.20)
        ].iloc[0]
        qini = qini_metrics_results.loc[
            (qini_metrics_results["feature_set"] == feature_set)
            & (qini_metrics_results["method"] == "uplift_model")
        ].iloc[0]
        validation_score = validation_results.loc[
            (validation_results["feature_set"] == feature_set)
            & (validation_results["model"] == selected_model_name),
            "mean_uplift_for_selection",
        ].iloc[0]
        summary_records.append(
            {
                "feature_set": feature_set,
                "feature_count": len(feature_columns),
                "selected_model": selected_model_name,
                "validation_mean_uplift_pp": validation_score * 100,
                "test_uplift_top_10_pp": top_10["uplift_pp"],
                "test_uplift_ci_lower_top_10_pp": top_10["uplift_ci_lower_pp"],
                "test_uplift_ci_upper_top_10_pp": top_10["uplift_ci_upper_pp"],
                "incremental_purchase_gain_vs_random_top_10": (
                    top_10["incremental_purchases_gain_vs_random"]
                ),
                "incremental_purchase_gain_ci_lower_top_10": (
                    top_10["incremental_purchases_gain_ci_lower"]
                ),
                "incremental_purchase_gain_ci_upper_top_10": (
                    top_10["incremental_purchases_gain_ci_upper"]
                ),
                "test_uplift_top_20_pp": top_20["uplift_pp"],
                "test_uplift_ci_lower_pp": top_20["uplift_ci_lower_pp"],
                "test_uplift_ci_upper_pp": top_20["uplift_ci_upper_pp"],
                "incremental_purchase_gain_vs_random_top_20": (
                    top_20["incremental_purchases_gain_vs_random"]
                ),
                "incremental_purchase_gain_ci_lower": (
                    top_20["incremental_purchases_gain_ci_lower"]
                ),
                "incremental_purchase_gain_ci_upper": (
                    top_20["incremental_purchases_gain_ci_upper"]
                ),
                "auuc": qini["auuc"],
                "qini_coefficient": qini["qini_coefficient"],
            }
        )
    summary = pd.DataFrame.from_records(summary_records)

    output_dir.mkdir(parents=True, exist_ok=True)
    validation_results.to_csv(
        output_dir / "feature_set_validation.csv",
        index=False,
        encoding="utf-8-sig",
    )
    policy_results.to_csv(
        output_dir / "feature_set_test_policy_evaluation.csv",
        index=False,
        encoding="utf-8-sig",
    )
    qini_curve_results.to_csv(
        output_dir / "feature_set_qini_curve.csv",
        index=False,
        encoding="utf-8-sig",
    )
    qini_metrics_results.to_csv(
        output_dir / "feature_set_qini_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    preprocessing_log.to_csv(
        output_dir / "seven_feature_preprocessing_log.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(
        output_dir / "feature_set_comparison_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    seven_feature_model, selected_model_name, selected_columns = selected_models[
        "rq2_significant_7"
    ]
    joblib.dump(
        {
            **_fitted_model_components(seven_feature_model),
            "model_name": selected_model_name,
            "feature_columns": selected_columns,
            "feature_set": "rq2_significant_7",
            "training_rows": len(train),
            "seed": SEED,
        },
        output_dir / "uplift_model_7_features.joblib",
    )
    _plot_comparison(policy_results, qini_curve_results, figure_path)

    print("특성 집합별 비교 결과:")
    print(summary.to_string(index=False))
    print(f"\n상세 결과: {output_dir}")
    print(f"시각화: {figure_path}")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="전체 18개 특성과 RQ2 유의 7개 특성 uplift 모델을 비교합니다."
    )
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--test", type=Path, default=TEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figure", type=Path, default=FIGURE_PATH)
    parser.add_argument("--bootstrap-replicates", type=int, default=300)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = _parse_args()
    run_comparison(
        train_path=arguments.train,
        test_path=arguments.test,
        output_dir=arguments.output_dir,
        figure_path=arguments.figure,
        bootstrap_replicates=arguments.bootstrap_replicates,
    )
