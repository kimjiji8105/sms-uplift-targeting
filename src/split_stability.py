"""데이터 분할을 바꿔 가며 모델 선택과 테스트 성능이 얼마나 흔들리는지 확인한다.

07·09 노트북은 7:3 분할 한 번(seed 42)의 결과다. 여기서는 학습·테스트를 합친
20만 명을 seed마다 다시 7:3으로 나누고, 같은 절차(내부 검증으로 후보 비교 →
선택 모델 재학습 → 테스트 평가)를 반복한다.

실행: python -m src.split_stability --seeds 1 2 3 4 5
(기존 분할을 먼저 한 번 돌려 07·09 결과가 재현되는지 확인한 뒤 새 분할을 돌린다)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import src.s_learner as sl
import src.uplift_model as um
from src.compare_uplift_feature_sets import SIGNIFICANT_FEATURES

OUTPUT_DIR = um.OUTPUT_DIR / "stability"
TEST_SIZE = 0.3
SHARES = (0.10, 0.20, 0.30, 0.50)


def _set_seed(seed: int) -> None:
    """내부 검증 분할·모델 random_state·동점 처리에 쓰는 seed를 한꺼번에 바꾼다."""
    um.SEED = seed
    sl.SEED = seed


def load_all() -> pd.DataFrame:
    """기존 학습·테스트 파일을 합쳐 20만 명 전체를 만든다."""
    full = pd.concat(
        [pd.read_parquet(um.TRAIN_PATH), pd.read_parquet(um.TEST_PATH)],
        ignore_index=True,
    )
    if full[um.ID_COLUMN].duplicated().any():
        raise ValueError("학습·테스트 파일에 같은 고객이 중복되어 있습니다.")
    return full


def split(full: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """05 노트북과 같은 방식(발송 여부 × 구매 여부 층화)으로 7:3 분할한다."""
    strata = full[um.TREATMENT_COLUMN].astype(str) + "_" + full[um.TARGET_COLUMN].astype(str)
    train_idx, test_idx = train_test_split(
        np.arange(len(full)), test_size=TEST_SIZE, stratify=strata, random_state=seed
    )
    return full.iloc[train_idx].reset_index(drop=True), full.iloc[test_idx].reset_index(drop=True)


def _arrays(frame: pd.DataFrame, columns: list[str]):
    features = um._prepare_features(frame, columns)
    treatment = frame[um.TREATMENT_COLUMN].to_numpy(dtype=int)
    target = frame[um.TARGET_COLUMN].to_numpy(dtype=int)
    return features, treatment, target


def run_seed(full: pd.DataFrame, seed: int, original: bool = False) -> dict[str, pd.DataFrame]:
    """seed 하나로 분할·선택·평가를 반복한다. original=True면 기존 train_v1/test_v1을 그대로 쓴다."""
    _set_seed(seed)
    started = time.time()
    if original:
        train, test = pd.read_parquet(um.TRAIN_PATH), pd.read_parquet(um.TEST_PATH)
    else:
        train, test = split(full, seed)
    label = "original" if original else f"seed_{seed}"
    columns = um._feature_columns(train)
    x_tr, t_tr, y_tr = _arrays(train, columns)
    x_te, t_te, y_te = _arrays(test, columns)

    # 1) 내부 검증으로 후보 비교 (07·09와 같은 함수)
    t_report, t_selected = um.compare_candidate_models(x_tr, t_tr, y_tr)
    s_report, s_selected = sl.compare_candidate_models(x_tr, t_tr, y_tr)
    selection = pd.concat(
        [t_report.assign(family="T-learner·Causal Forest"), s_report.assign(family="S-learner")],
        ignore_index=True,
    ).assign(split=label)

    # 2) 전체 학습 데이터로 재학습: 선택 모델 + 비교용 고정 모델(Causal Forest, S-learner RF)
    t_models = {name: um.fit_selected_model(x_tr, t_tr, y_tr, name) for name in {t_selected, "causal_forest"}}
    s_models = {name: sl.fit_selected_model(x_tr, t_tr, y_tr, name) for name in {s_selected, "random_forest"}}
    seven = sorted(SIGNIFICANT_FEATURES)
    cf7 = um.fit_selected_model(x_tr[seven], t_tr, y_tr, "causal_forest")

    purchase_count = x_te["구매횟수"].to_numpy(dtype=float)
    rankings = {
        "selected_t": t_models[t_selected].predict_uplift(x_te),
        "selected_s": s_models[s_selected].predict_uplift(x_te),
        "causal_forest": t_models["causal_forest"].predict_uplift(x_te),
        "s_learner_rf": s_models["random_forest"].predict_uplift(x_te),
        "causal_forest_7": cf7.predict_uplift(x_te[seven]),
        "low_purchase_count_rule": -purchase_count,
        "purchase_history": purchase_count,
    }

    # 3) 테스트 평가: 발송 비율별 uplift와 Qini
    evaluation, baseline = um._evaluate_rankings(y_te, t_te, rankings, SHARES, seed)
    evaluation["incremental_vs_random"] = evaluation["selected_customers"] * (
        evaluation["uplift"] - baseline
    )
    _, qini = um._qini_evaluation(y_te, t_te, rankings)
    names = {"selected_t": t_selected, "selected_s": s_selected}
    evaluation = evaluation.assign(split=label, model_name=evaluation["method"].map(names))
    qini = qini.assign(split=label, model_name=qini["method"].map(names))
    print(
        f"{label}: T={t_selected}, S={s_selected}, "
        f"baseline={baseline * 100:.2f}%p, {time.time() - started:.0f}s",
        flush=True,
    )
    return {"selection": selection, "evaluation": evaluation, "qini": qini}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--skip-original", action="store_true", help="기존 분할(07·09) 재현 실행을 건너뛴다")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    full = load_all()
    collected: dict[str, list[pd.DataFrame]] = {"selection": [], "evaluation": [], "qini": []}
    runs = ([] if args.skip_original else [(um.SEED, True)]) + [(seed, False) for seed in args.seeds]
    for seed, original in runs:
        for key, frame in run_seed(full, seed, original).items():
            collected[key].append(frame)
            # seed마다 저장해 중간에 멈춰도 결과가 남게 한다
            pd.concat(collected[key], ignore_index=True).to_csv(
                args.output_dir / f"stability_{key}.csv", index=False, encoding="utf-8-sig"
            )


if __name__ == "__main__":
    main()
