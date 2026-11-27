"""고객 단위 구매 요약 (purchases를 나눠 읽어 계산)."""

import pandas as pd

from src.data_loader import DATE_COLS, RAW_DIR

USECOLS = [
    "client_id", "transaction_id", "transaction_datetime", "purchase_sum",
    "regular_points_spent", "express_points_spent",
]


def _receipts(chunk: pd.DataFrame) -> pd.DataFrame:
    """상품 줄을 영수증 단위로 줄인다. 영수증 공통 값은 하나만 남긴다."""
    chunk = chunk.assign(spent=chunk["regular_points_spent"] + chunk["express_points_spent"])
    return chunk.groupby("transaction_id", sort=False).agg(
        client_id=("client_id", "first"),
        datetime=("transaction_datetime", "first"),
        purchase_sum=("purchase_sum", "first"),
        spent=("spent", "first"),
    )


def _client_summary(receipts: pd.DataFrame, ref_date: pd.Timestamp) -> pd.DataFrame:
    """영수증 단위 표를 고객 단위로 요약한다."""
    out = receipts.groupby("client_id").agg(
        구매횟수=("purchase_sum", "size"),
        총구매금액=("purchase_sum", "sum"),
        평균구매금액=("purchase_sum", "mean"),
        마지막구매=("datetime", "max"),
        포인트사용비율=("spent", lambda s: (s < 0).mean()),
    )
    out["경과일"] = (ref_date - out["마지막구매"]).dt.days
    return out.drop(columns="마지막구매")


def summarize_purchases_by_client(ref_date: pd.Timestamp, chunksize: int = 2_000_000) -> pd.DataFrame:
    """purchases 전체를 나눠 읽어 고객별 구매 요약을 만든다.

    purchases는 client_id 순으로 정렬되어 있다. 조각 경계에서 한 고객의 기록이 잘리지 않도록,
    각 조각의 마지막 고객 기록은 다음 조각으로 넘겨서 함께 계산한다.
    """
    path = RAW_DIR / "purchases.csv.gz"
    reader = pd.read_csv(path, usecols=USECOLS, parse_dates=DATE_COLS["purchases"], chunksize=chunksize)
    results, carry = [], None
    for i, chunk in enumerate(reader):
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        last_client = chunk["client_id"].iloc[-1]
        carry = chunk[chunk["client_id"] == last_client]
        done = chunk[chunk["client_id"] != last_client]
        if len(done):
            results.append(_client_summary(_receipts(done), ref_date))
        print(f"[chunk {i + 1}] 누적 고객 {sum(len(r) for r in results):,}명")
    if carry is not None and len(carry):
        results.append(_client_summary(_receipts(carry), ref_date))
    return pd.concat(results)
