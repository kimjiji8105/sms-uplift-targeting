"""저장된 uplift 모델 결과 해석.

07(Causal Forest)·09(S-learner Random Forest) 실행으로 저장된 모델을 불러와
테스트 고객에서 다음을 계산한다. 모델은 다시 학습하지 않는다.

1. 점수 10분위별 예측 uplift와 관측 uplift (점수 보정 확인, 역효과 고객 확인)
2. 짝지은 부트스트랩: 같은 재표집 고객에서 두 정책의 uplift 차이와 95% 구간
3. 대리 모델 + SHAP: 고객 특성 → 모델 uplift 점수를 설명하는 변수 중요도
4. 얕은 결정나무 규칙: 점수가 높은 고객을 사람이 읽을 수 있는 규칙으로 요약
5. 상위 20% 고객 프로필: 발송 추천 고객과 나머지 고객의 특성 비교

실행 예:
    python -m src.interpret_uplift
"""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from matplotlib import font_manager
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor, export_text

from src import s_learner, uplift_model

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
TRAIN_PATH = DATA_DIR / "train_v1.parquet"
TEST_PATH = DATA_DIR / "test_v1.parquet"
CF_MODEL_PATH = DATA_DIR / "uplift_model.joblib"
S_MODEL_PATH = DATA_DIR / "s_learner" / "s_learner_model.joblib"
OUTPUT_DIR = DATA_DIR / "interpretation"
FIGURE_DIR = ROOT / "figures"

SEED = 42
PAIRED_SHARES = (0.10, 0.20, 0.30, 0.50)
PROFILE_SHARE = 0.20
SHAP_SAMPLE = 5000

METHOD_LABELS = {
    "causal_forest": "Causal Forest",
    "s_learner_rf": "S-learner RF",
    "low_purchase_rule": "구매횟수 적은 순",
}


def _configure_korean_font() -> None:
    """그래프 한글이 깨지지 않도록 설치된 한글 글꼴을 고른다."""
    preferred = {
        "Darwin": ("AppleGothic", "Apple SD Gothic Neo"),
        "Windows": ("Malgun Gothic",),
    }.get(platform.system(), ())
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for name in (*preferred, "Noto Sans CJK KR", "NanumGothic"):
        if name in installed:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def _ranks(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """점수가 높을수록 작은 순위(0부터). 동점은 무작위로 푼다."""
    order = np.lexsort((rng.random(len(scores)), -scores))
    ranks = np.empty(len(scores), dtype=np.int64)
    ranks[order] = np.arange(len(scores))
    return ranks


def _uplift_with_se(target: np.ndarray, treatment: np.ndarray) -> tuple[float, float]:
    """발송군 구매율 − 미발송군 구매율과 그 표준오차."""
    treated, control = target[treatment == 1], target[treatment == 0]
    p1, p0 = treated.mean(), control.mean()
    se = np.sqrt(p1 * (1 - p1) / len(treated) + p0 * (1 - p0) / len(control))
    return float(p1 - p0), float(se)


# ---------------------------------------------------------------- 1. 10분위
def decile_table(
    scores: dict[str, np.ndarray],
    target: np.ndarray,
    treatment: np.ndarray,
) -> pd.DataFrame:
    """점수 10분위(1 = 점수 상위 10%)별 예측 uplift와 관측 uplift."""
    rng = np.random.default_rng(SEED)
    records = []
    for method, score in scores.items():
        decile = _ranks(score, rng) * 10 // len(score) + 1
        for d in range(1, 11):
            mask = decile == d
            uplift, se = _uplift_with_se(target[mask], treatment[mask])
            records.append(
                {
                    "method": method,
                    "decile": d,
                    "customers": int(mask.sum()),
                    "predicted_uplift_pp": float(score[mask].mean() * 100)
                    if method != "low_purchase_rule"
                    else np.nan,
                    "observed_uplift_pp": uplift * 100,
                    "observed_ci_lower_pp": (uplift - 1.96 * se) * 100,
                    "observed_ci_upper_pp": (uplift + 1.96 * se) * 100,
                    "control_purchase_rate_pct": float(
                        target[mask & (treatment == 0)].mean() * 100
                    ),
                    "treated_purchase_rate_pct": float(
                        target[mask & (treatment == 1)].mean() * 100
                    ),
                }
            )
    return pd.DataFrame.from_records(records)


def plot_deciles(table: pd.DataFrame, path: Path) -> None:
    """방식별 10분위 관측 uplift(막대, 95% 구간)와 예측 uplift(점)."""
    methods = list(table["method"].unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 4), sharey=True)
    for ax, method in zip(np.atleast_1d(axes), methods):
        part = table[table["method"] == method]
        err = [
            part["observed_uplift_pp"] - part["observed_ci_lower_pp"],
            part["observed_ci_upper_pp"] - part["observed_uplift_pp"],
        ]
        ax.bar(part["decile"], part["observed_uplift_pp"], color="#4C78A8", alpha=0.8,
               yerr=err, capsize=3, label="관측 uplift (95% 구간)")
        if part["predicted_uplift_pp"].notna().any():
            ax.plot(part["decile"], part["predicted_uplift_pp"], "o-", color="#F58518",
                    label="모델 예측 uplift")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(METHOD_LABELS.get(method, method))
        ax.set_xlabel("점수 10분위 (1 = 상위 10%)")
        ax.set_xticks(range(1, 11))
        ax.grid(axis="y", alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("uplift (%p)")
    np.atleast_1d(axes)[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("테스트 고객 점수 10분위별 문자 효과")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------- 2. 짝지은 부트스트랩
def paired_bootstrap(
    scores: dict[str, np.ndarray],
    target: np.ndarray,
    treatment: np.ndarray,
    pairs: list[tuple[str, str]],
    shares: tuple[float, ...] = PAIRED_SHARES,
    replicates: int = 500,
) -> pd.DataFrame:
    """같은 재표집 고객에서 두 정책 상위 k% uplift 차이의 95% 구간.

    각 정책을 따로 부트스트랩하면 두 구간이 겹쳐도 차이가 유의한지 알 수 없다.
    같은 재표집 표본에서 차이를 계산해야 두 정책이 공유하는 흔들림이 상쇄된다.
    """
    rng = np.random.default_rng(SEED + 7)
    ranks = {m: _ranks(s, np.random.default_rng(SEED)) for m, s in scores.items()}
    arms = [np.flatnonzero(treatment == v) for v in (0, 1)]
    n = len(target)

    def top_uplift(positions: np.ndarray, method: str, share: float) -> float:
        k = int(np.ceil(len(positions) * share))
        chosen = positions[np.argsort(ranks[method][positions], kind="stable")[:k]]
        return _uplift_with_se(target[chosen], treatment[chosen])[0]

    point = {
        (m, s): top_uplift(np.arange(n), m, s) for m in scores for s in shares
    }
    samples: dict[tuple[str, str, float], list[float]] = {
        (a, b, s): [] for a, b in pairs for s in shares
    }
    for _ in range(replicates):
        positions = np.concatenate([rng.choice(arm, len(arm), replace=True) for arm in arms])
        cache = {(m, s): top_uplift(positions, m, s) for m in scores for s in shares}
        for a, b, s in samples:
            samples[(a, b, s)].append(cache[(a, s)] - cache[(b, s)])

    records = []
    for (a, b, s), values in samples.items():
        values = np.asarray(values)
        lower, upper = np.percentile(values, [2.5, 97.5])
        diff = point[(a, s)] - point[(b, s)]
        records.append(
            {
                "policy_a": a,
                "policy_b": b,
                "send_share": s,
                "uplift_a_pp": point[(a, s)] * 100,
                "uplift_b_pp": point[(b, s)] * 100,
                "difference_pp": diff * 100,
                "difference_ci_lower_pp": lower * 100,
                "difference_ci_upper_pp": upper * 100,
                "share_of_replicates_a_better": float((values > 0).mean()),
                "incremental_purchase_difference": diff * int(np.ceil(n * s)),
            }
        )
    return pd.DataFrame.from_records(records)


# ------------------------------------------------------ 3. 대리 모델 SHAP
def _encode(features: pd.DataFrame) -> pd.DataFrame:
    """대리 모델 입력: 성별만 범주형으로 두고 나머지는 그대로(결측은 LightGBM이 처리)."""
    encoded = features.copy()
    encoded["성별"] = encoded["성별"].astype("category")
    return encoded


def surrogate_shap(
    train_features: pd.DataFrame,
    train_scores: np.ndarray,
    test_features: pd.DataFrame,
    test_scores: np.ndarray,
    label: str,
    figure_path: Path,
) -> tuple[pd.DataFrame, float]:
    """특성 → uplift 점수 대리 모델을 학습하고 SHAP으로 변수 기여를 계산한다.

    Causal Forest·S-learner 모두 점수 하나(uplift)를 내므로, 같은 방법(점수를 따라 하는
    LightGBM 회귀)으로 두 모델을 같은 기준에서 설명한다. 대리 모델이 원래 점수를
    얼마나 재현하는지(테스트 R²)를 함께 보고한다.
    """
    x_train, x_test = _encode(train_features), _encode(test_features)
    x_test["성별"] = pd.Categorical(x_test["성별"], categories=x_train["성별"].cat.categories)
    surrogate = LGBMRegressor(
        n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=SEED, verbosity=-1,
    )
    surrogate.fit(x_train, train_scores * 100)
    r2 = r2_score(test_scores * 100, surrogate.predict(x_test))

    sample = x_test.sample(min(SHAP_SAMPLE, len(x_test)), random_state=SEED)
    explanation = shap.TreeExplainer(surrogate)(sample)
    importance = (
        pd.DataFrame(
            {
                "feature": sample.columns,
                "mean_abs_shap_pp": np.abs(explanation.values).mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap_pp", ascending=False)
        .reset_index(drop=True)
    )
    # 방향: 특성값이 클수록 uplift가 커지는지(+) 작아지는지(−). 숫자형만.
    directions = []
    for feature in importance["feature"]:
        if feature == "성별":
            directions.append(np.nan)
            continue
        col = sample.columns.get_loc(feature)
        values = sample[feature].to_numpy(dtype=float)
        ok = ~np.isnan(values)
        directions.append(
            float(pd.Series(values[ok]).corr(pd.Series(explanation.values[ok, col]),
                                             method="spearman"))
        )
    importance["direction_spearman"] = directions
    importance.insert(0, "model", label)

    plt.figure()
    shap.plots.beeswarm(explanation, max_display=12, show=False)
    plt.title(f"{label}: 고객 특성이 uplift 점수에 주는 영향 (대리 모델 R²={r2:.2f})")
    plt.xlabel("SHAP 값 (uplift 점수 기여, %p)")
    plt.tight_layout()
    plt.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close()
    return importance, float(r2)


# ------------------------------------------------------- 4. 결정나무 규칙
def tree_rules(features: pd.DataFrame, scores: np.ndarray, depth: int = 3) -> tuple[str, float]:
    """점수를 깊이 3 결정나무로 요약한 규칙과 설명력(R²)."""
    x = features.drop(columns="성별").copy()
    x = x.fillna(x.median(numeric_only=True))
    tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=1000, random_state=SEED)
    tree.fit(x, scores * 100)
    return export_text(tree, feature_names=list(x.columns), decimals=2), float(
        tree.score(x, scores * 100)
    )


# ------------------------------------------------------- 5. 상위 고객 프로필
def profile(
    features: pd.DataFrame,
    scores: np.ndarray,
    target: np.ndarray,
    treatment: np.ndarray,
    share: float = PROFILE_SHARE,
) -> pd.DataFrame:
    """점수 상위 share 고객과 나머지 고객의 특성 중앙값·평균·표준화 차이."""
    ranks = _ranks(scores, np.random.default_rng(SEED))
    top = ranks < int(np.ceil(len(scores) * share))
    records = []
    for column in features.columns:
        if column == "성별":
            for value in sorted(features[column].dropna().unique()):
                a = (features.loc[top, column] == value).mean()
                b = (features.loc[~top, column] == value).mean()
                records.append({"feature": f"성별={value} 비율", "top_median": np.nan,
                                "rest_median": np.nan, "top_mean": a, "rest_mean": b,
                                "smd": (a - b) / np.sqrt((a * (1 - a) + b * (1 - b)) / 2)})
            continue
        a, b = features.loc[top, column], features.loc[~top, column]
        pooled = np.sqrt((a.var() + b.var()) / 2)
        records.append(
            {
                "feature": column,
                "top_median": a.median(),
                "rest_median": b.median(),
                "top_mean": a.mean(),
                "rest_mean": b.mean(),
                "smd": (a.mean() - b.mean()) / pooled if pooled > 0 else 0.0,
            }
        )
    table = pd.DataFrame.from_records(records)
    table = table.reindex(table["smd"].abs().sort_values(ascending=False).index)

    summary = []
    top_pct = int(round(share * 100))
    for name, mask, pct in (("상위", top, top_pct), ("나머지", ~top, 100 - top_pct)):
        uplift, se = _uplift_with_se(target[mask], treatment[mask])
        summary.append(
            {
                "feature": f"[{name} {pct}%] 관측 uplift %p (±1.96SE)",
                "top_mean" if name == "상위" else "rest_mean": f"{uplift * 100:.2f} ± {1.96 * se * 100:.2f}",
            }
        )
        summary.append(
            {
                "feature": f"[{name}] 미발송군 구매율 %",
                "top_mean" if name == "상위" else "rest_mean": f"{target[mask & (treatment == 0)].mean() * 100:.1f}",
            }
        )
    return pd.concat([table, pd.DataFrame(summary)], ignore_index=True)


# ------------------------------------------------------------------ 실행
def run(bootstrap_replicates: int = 500) -> None:
    _configure_korean_font()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in (CF_MODEL_PATH, S_MODEL_PATH):
        if not path.exists():
            raise FileNotFoundError(f"{path}가 없습니다. 07·09 단계를 먼저 실행하세요.")
    cf_artifact = joblib.load(CF_MODEL_PATH)
    s_artifact = joblib.load(S_MODEL_PATH)

    train = pd.read_parquet(TRAIN_PATH)
    test = pd.read_parquet(TEST_PATH)
    columns = cf_artifact["feature_columns"]
    if list(s_artifact["feature_columns"]) != list(columns):
        raise ValueError("두 모델의 특성 열이 다릅니다.")
    target = test["target"].to_numpy(dtype=np.int8)
    treatment = test["treatment_flg"].to_numpy(dtype=np.int8)

    print("[1/5] 테스트·학습 고객 점수 계산")
    test_scores = {
        "causal_forest": uplift_model.predict_uplift_from_artifact(cf_artifact, test),
        "s_learner_rf": s_learner.predict_uplift_from_artifact(s_artifact, test),
        "low_purchase_rule": -test["구매횟수"].to_numpy(dtype=float),
    }
    train_scores = {
        "causal_forest": uplift_model.predict_uplift_from_artifact(cf_artifact, train),
        "s_learner_rf": s_learner.predict_uplift_from_artifact(s_artifact, train),
    }
    print("  두 모델 점수 순위 상관(Spearman):",
          round(pd.Series(test_scores["causal_forest"]).corr(
              pd.Series(test_scores["s_learner_rf"]), method="spearman"), 3))

    print("[2/5] 10분위 점수 보정표")
    deciles = decile_table(test_scores, target, treatment)
    deciles.to_csv(OUTPUT_DIR / "decile_calibration.csv", index=False, encoding="utf-8-sig")
    plot_deciles(deciles, FIGURE_DIR / "interpret_decile_calibration.png")

    print(f"[3/5] 짝지은 부트스트랩 ({bootstrap_replicates}회)")
    paired = paired_bootstrap(
        test_scores, target, treatment,
        pairs=[("causal_forest", "low_purchase_rule"),
               ("s_learner_rf", "low_purchase_rule"),
               ("s_learner_rf", "causal_forest")],
        replicates=bootstrap_replicates,
    )
    paired.to_csv(OUTPUT_DIR / "paired_bootstrap.csv", index=False, encoding="utf-8-sig")

    print("[4/5] 대리 모델 SHAP, 결정나무 규칙")
    importances, rules_text = [], []
    for method in ("causal_forest", "s_learner_rf"):
        imp, r2 = surrogate_shap(
            train[columns], train_scores[method], test[columns], test_scores[method],
            METHOD_LABELS[method], FIGURE_DIR / f"interpret_shap_{method}.png",
        )
        imp["surrogate_test_r2"] = r2
        importances.append(imp)
        rules, tree_r2 = tree_rules(test[columns], test_scores[method])
        rules_text.append(f"## {METHOD_LABELS[method]} (깊이 3 나무 R²={tree_r2:.2f}, 값 = 평균 예측 uplift %p)\n{rules}")
    pd.concat(importances).to_csv(OUTPUT_DIR / "shap_importance.csv", index=False, encoding="utf-8-sig")
    (OUTPUT_DIR / "tree_rules.txt").write_text("\n".join(rules_text), encoding="utf-8")

    print("[5/5] 상위 20% 고객 프로필")
    for method in ("causal_forest", "s_learner_rf"):
        profile(test[columns], test_scores[method], target, treatment).to_csv(
            OUTPUT_DIR / f"top20_profile_{method}.csv", index=False, encoding="utf-8-sig"
        )
    print(f"  결과: {OUTPUT_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    run(parser.parse_args().bootstrap_replicates)


if __name__ == "__main__":
    main()
