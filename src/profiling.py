"""데이터 파악용 프로파일링 함수."""

import pandas as pd

from src.data_loader import DATE_COLS, RAW_DIR


def profile_table(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """테이블의 변수별 타입, 결측, 고유값 수, 최소·최대, 예시값을 정리한다."""
    rows = []
    for col in df.columns:
        s = df[col]
        is_num_or_date = pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s)
        rows.append({
            "table": table,
            "column": col,
            "dtype": str(s.dtype),
            "n_rows": len(s),
            "null_count": int(s.isna().sum()),
            "null_rate": round(s.isna().mean(), 4),
            "n_unique": int(s.nunique(dropna=True)),
            "min": s.min() if is_num_or_date else None,
            "max": s.max() if is_num_or_date else None,
            "example": ", ".join(map(str, s.dropna().unique()[:3])),
        })
    return pd.DataFrame(rows)


def value_table(s: pd.Series, n: int = 20) -> pd.DataFrame:
    """변수의 값 종류별 개수와 비율을 보여준다. 결측도 하나의 값으로 센다."""
    counts = s.value_counts(dropna=False)
    out = pd.DataFrame({"count": counts, "ratio": (counts / len(s)).round(4)})
    print(f"[{s.name}] 고유값 {s.nunique(dropna=False):,}개 중 상위 {min(n, len(out))}개")
    return out.head(n)


def profile_purchases_chunked(
    chunksize: int = 2_000_000, max_chunks: int | None = None
) -> tuple[pd.DataFrame, dict, pd.Series]:
    """purchases를 나눠 읽으며 변수별 결측·최소·최대·고유값 수와 날짜별 행 수를 집계한다.

    메모리 8GB 환경에서 전체(약 4,500만 행)를 한 번에 읽을 수 없어서 청크 단위로 처리한다.
    반환: (변수 프로파일 DataFrame, 키별 고유값 집합 dict, 날짜별 행 수 Series)
    """
    path = RAW_DIR / "purchases.csv.gz"
    id_cols = ["client_id", "transaction_id", "product_id", "store_id"]
    n_rows = 0
    nulls: dict[str, int] = {}
    mins: dict = {}
    maxs: dict = {}
    examples: dict[str, str] = {}
    dtypes: dict[str, str] = {}
    uniques: dict[str, set] = {c: set() for c in id_cols}
    daily = []

    reader = pd.read_csv(path, parse_dates=DATE_COLS["purchases"], chunksize=chunksize)
    for i, chunk in enumerate(reader):
        if max_chunks is not None and i >= max_chunks:
            break
        n_rows += len(chunk)
        daily.append(chunk["transaction_datetime"].dt.date.value_counts())
        for col in chunk.columns:
            s = chunk[col]
            nulls[col] = nulls.get(col, 0) + int(s.isna().sum())
            dtypes.setdefault(col, str(s.dtype))
            examples.setdefault(col, ", ".join(map(str, s.dropna().unique()[:3])))
            if col in id_cols:
                uniques[col].update(s.dropna().unique())
            elif pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
                cmin, cmax = s.min(), s.max()
                mins[col] = cmin if col not in mins else min(mins[col], cmin)
                maxs[col] = cmax if col not in maxs else max(maxs[col], cmax)
        print(f"[chunk {i + 1}] 누적 {n_rows:,}행")

    rows = []
    for col in dtypes:
        rows.append({
            "table": "purchases",
            "column": col,
            "dtype": dtypes[col],
            "n_rows": n_rows,
            "null_count": nulls[col],
            "null_rate": round(nulls[col] / n_rows, 4),
            "n_unique": len(uniques[col]) if col in uniques else None,
            "min": mins.get(col),
            "max": maxs.get(col),
            "example": examples[col],
        })
    daily_rows = pd.concat(daily).groupby(level=0).sum().sort_index().rename("rows")
    daily_rows.index = pd.to_datetime(daily_rows.index)
    return pd.DataFrame(rows), uniques, daily_rows


def coverage(left: set, right: set, left_name: str, right_name: str) -> dict:
    """left의 키가 right에 얼마나 포함되는지 확인한다."""
    inter = len(left & right)
    return {
        "확인": f"{left_name} → {right_name}",
        "기준 키 수": len(left),
        "포함된 수": inter,
        "포함 비율": round(inter / len(left), 4) if left else None,
        "빠진 수": len(left) - inter,
    }
