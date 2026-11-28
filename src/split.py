"""학습/평가 분할 (04, 05 노트북이 같은 함수를 쓴다)."""

import pandas as pd
from sklearn.model_selection import train_test_split

TEST_SIZE = 0.3
SEED = 42


def make_split(uplift_train: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = SEED) -> pd.DataFrame:
    """고객 단위로 학습/평가를 나눈다. 발송 여부 × 구매 여부 4개 그룹으로 층화한다.

    마트 변수와 관계없이 uplift_train(client_id, treatment_flg, target)만으로 정해지므로,
    마트를 만들기 전에도 같은 분할을 얻을 수 있다.
    반환: client_id, split("train" / "test")
    """
    strata = uplift_train["treatment_flg"].astype(str) + "_" + uplift_train["target"].astype(str)
    train_ids, test_ids = train_test_split(
        uplift_train["client_id"], test_size=test_size, stratify=strata, random_state=seed,
    )
    split = pd.DataFrame({
        "client_id": pd.concat([train_ids, test_ids]),
        "split": ["train"] * len(train_ids) + ["test"] * len(test_ids),
    })
    return split.sort_values("client_id").reset_index(drop=True)
