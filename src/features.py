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
    agg = dict(
        client_id=("client_id", "first"),
        datetime=("transaction_datetime", "first"),
        purchase_sum=("purchase_sum", "first"),
        spent=("spent", "first"),
    )
    if "express_points_received" in chunk.columns:
        agg["express_received"] = ("express_points_received", "first")
    return chunk.groupby("transaction_id", sort=False).agg(**agg)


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


def load_receipt_dates(chunksize: int = 2_000_000) -> pd.DataFrame:
    """purchases를 나눠 읽어 영수증 1장 = 1행(client_id, transaction_id, transaction_datetime)으로 줄인다.

    기준 시점과 최근 기간을 정할 때 쓴다 (04 노트북 1장). 일시는 영수증 공통 값이라 영수증마다 하나만 남긴다.
    """
    path = RAW_DIR / "purchases.csv.gz"
    cols = ["client_id", "transaction_id", "transaction_datetime"]
    reader = pd.read_csv(path, usecols=cols, parse_dates=["transaction_datetime"], chunksize=chunksize)
    parts = [chunk.drop_duplicates("transaction_id") for chunk in reader]
    return pd.concat(parts).drop_duplicates("transaction_id").reset_index(drop=True)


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


# ---------------------------------------------------------------------------
# 마트용 구매 파생변수 (04 노트북)
# ---------------------------------------------------------------------------

MART_USECOLS = USECOLS + ["express_points_received", "product_id", "trn_sum_from_iss"]


def _mart_block(lines: pd.DataFrame, products: pd.DataFrame, ref_date: pd.Timestamp,
                recent_days: int, history_start: pd.Timestamp) -> pd.DataFrame:
    """고객 기록이 온전히 들어 있는 조각 하나로 고객별 구매 파생변수를 계산한다."""
    recent_start = ref_date - pd.Timedelta(days=recent_days)
    months_before = (recent_start - history_start).days / 30

    # 영수증 단위: 영수증 공통 값은 하나만 남긴다
    rec = _receipts(lines).sort_values(["client_id", "datetime"])
    rec["gap_days"] = rec.groupby("client_id")["datetime"].diff().dt.days  # 일 단위 (같은 날 재구매는 0)
    rec["is_recent"] = rec["datetime"] >= recent_start
    rec["recent_sum"] = rec["purchase_sum"].where(rec["is_recent"], 0)
    # 시간대 변수(이른·늦은시간구매비율, 주말구매비율)는 04 노트북 2.4에서 구간을 정한 뒤 영수증 날짜로 계산한다

    out = rec.groupby("client_id").agg(
        구매횟수=("purchase_sum", "size"),
        평균구매금액=("purchase_sum", "mean"),
        마지막구매=("datetime", "max"),
        평균구매간격=("gap_days", "mean"),
        최근구매횟수=("is_recent", "sum"),
        최근30일구매금액=("recent_sum", "sum"),
        포인트사용비율=("spent", lambda s: (s < 0).mean()),
        프로모션포인트비율=("express_received", lambda s: (s > 0).mean()),
    )
    out["총구매금액"] = out["구매횟수"] * out["평균구매금액"]
    out["경과일"] = (ref_date - out["마지막구매"]).dt.days
    out["주기대비경과"] = out["경과일"] / out["평균구매간격"].where(out["평균구매간격"] > 0)
    prior = out["구매횟수"] - out["최근구매횟수"]
    out["최근30일에만구매"] = (prior == 0).astype(int)   # 구매 이력 중 최근 기간에만 구매 (신규 고객이라는 뜻은 아님)
    out["최근추세"] = out["최근구매횟수"] / (prior / months_before).where(prior > 0)

    # 상품 줄 단위: 상품 정보를 붙여 금액 비중을 계산한다 (상품 줄 금액 trn_sum_from_iss 기준)
    li = lines[["client_id", "product_id", "trn_sum_from_iss"]].merge(products, on="product_id", how="left")
    li["pb_sum"] = li["trn_sum_from_iss"].where(li["is_own_trademark"] == "1", 0)
    li["alcohol_sum"] = li["trn_sum_from_iss"].where(li["is_alcohol"] == "1", 0)
    item = li.groupby("client_id")[["trn_sum_from_iss", "pb_sum", "alcohol_sum"]].sum()
    total = item["trn_sum_from_iss"].where(item["trn_sum_from_iss"] > 0)
    out["PB비중"] = item["pb_sum"] / total
    out["주류비중"] = item["alcohol_sum"] / total

    cat = li.pivot_table(index="client_id", columns="level_1", values="trn_sum_from_iss", aggfunc="sum", fill_value=0)
    cat_share = cat.div(total, axis=0)
    out = out.join(cat_share.add_prefix("대분류비중_"))
    out["선호대분류"] = cat.idxmax(axis=1).where(cat.sum(axis=1) > 0)

    # 검토용 후보 전체를 돌려준다. 마트에 넣을 변수는 04 노트북에서 검토 후 고른다
    return out.drop(columns=["마지막구매", "최근구매횟수"])


def build_purchase_features(products: pd.DataFrame, ref_date: pd.Timestamp, recent_days: int = 30,
                            history_start: pd.Timestamp = pd.Timestamp("2018-11-21"),
                            chunksize: int = 2_000_000, max_chunks: int | None = None) -> pd.DataFrame:
    """purchases 전체를 나눠 읽어 고객별 구매 파생변수를 만든다.

    - purchases는 client_id 순으로 정렬되어 있다. 조각 경계에서 고객 기록이 잘리지 않도록
      각 조각의 마지막 고객 기록은 다음 조각으로 넘겨서 함께 계산한다.
    - products는 product_id, level_1, is_own_trademark, is_alcohol 열이 있어야 한다 (문자열 타입).
    """
    products = products[["product_id", "level_1", "is_own_trademark", "is_alcohol"]]
    reader = pd.read_csv(RAW_DIR / "purchases.csv.gz", usecols=MART_USECOLS,
                         parse_dates=DATE_COLS["purchases"], chunksize=chunksize)
    results, carry = [], None
    for i, chunk in enumerate(reader):
        if max_chunks is not None and i >= max_chunks:
            carry = None  # 시험 실행: 마지막 고객은 기록이 잘렸을 수 있어 버린다
            break
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        last_client = chunk["client_id"].iloc[-1]
        carry = chunk[chunk["client_id"] == last_client]
        done = chunk[chunk["client_id"] != last_client]
        if len(done):
            results.append(_mart_block(done, products, ref_date, recent_days, history_start))
        print(f"[chunk {i + 1}] 누적 고객 {sum(len(r) for r in results):,}명")
    if carry is not None and len(carry):
        results.append(_mart_block(carry, products, ref_date, recent_days, history_start))
    return pd.concat(results)


# ---------------------------------------------------------------------------
# 카테고리 구매 패턴 (04 노트북 2.4)
# ---------------------------------------------------------------------------

def _category_block(lines: pd.DataFrame, products: pd.DataFrame, level: str):
    """고객 기록이 온전히 들어 있는 조각 하나로 카테고리별 구매 시점과 고객별 카테고리 구매 일자를 요약한다."""
    li = lines[["client_id", "transaction_id", "transaction_datetime", "product_id"]].merge(
        products[["product_id", level]], on="product_id", how="left").dropna(subset=[level])
    # 영수증 × 카테고리 단위: 한 영수증에 같은 카테고리 상품이 여러 줄이어도 한 번만 센다
    rc = li.drop_duplicates(["transaction_id", level])
    dt = rc["transaction_datetime"]
    time_counts = rc.assign(요일=dt.dt.dayofweek, 시간=dt.dt.hour).groupby([level, "요일", "시간"]).size()

    # 고객 × 카테고리 단위: 구매한 날짜(일 단위)로 횟수, 평균 재구매 간격, 마지막 구매일
    days = rc.assign(date=dt.dt.normalize())[["client_id", level, "date"]].drop_duplicates()
    days = days.sort_values(["client_id", level, "date"])
    days["gap"] = days.groupby(["client_id", level])["date"].diff().dt.days
    client_cat = days.groupby(["client_id", level]).agg(
        구매일수=("date", "size"), 평균재구매간격=("gap", "mean"), 마지막구매일=("date", "max"))
    return time_counts, client_cat


def category_patterns(products: pd.DataFrame, level: str = "level_1", chunksize: int = 2_000_000,
                      max_chunks: int | None = None):
    """purchases 전체를 나눠 읽어 카테고리별 구매 시점 분포와 고객 × 카테고리 구매 요약을 만든다.

    반환: (카테고리 × 요일 × 시간별 영수증 수, 고객 × 카테고리별 구매일수·평균재구매간격·마지막구매일)
    """
    cols = ["client_id", "transaction_id", "transaction_datetime", "product_id"]
    reader = pd.read_csv(RAW_DIR / "purchases.csv.gz", usecols=cols,
                         parse_dates=DATE_COLS["purchases"], chunksize=chunksize)
    times, cats, carry = [], [], None
    for i, chunk in enumerate(reader):
        if max_chunks is not None and i >= max_chunks:
            carry = None
            break
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        last_client = chunk["client_id"].iloc[-1]
        carry = chunk[chunk["client_id"] == last_client]
        done = chunk[chunk["client_id"] != last_client]
        if len(done):
            t, c = _category_block(done, products, level)
            times.append(t); cats.append(c)
        print(f"[chunk {i + 1}] 누적 고객·카테고리 {sum(len(c) for c in cats):,}건")
    if carry is not None and len(carry):
        t, c = _category_block(carry, products, level)
        times.append(t); cats.append(c)
    time_counts = pd.concat(times).groupby(level=[0, 1, 2]).sum()
    return time_counts, pd.concat(cats)
