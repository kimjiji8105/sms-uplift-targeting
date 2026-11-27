"""X5 RetailHero Uplift 데이터 다운로드 및 로드."""

import shutil
import ssl
import urllib.request
from pathlib import Path

import certifi
import pandas as pd

# macOS python.org 설치판은 기본 인증서가 없어 HTTPS 다운로드가 실패하므로 certifi 인증서를 사용한다.
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

BASE_URL = "https://huggingface.co/datasets/pytorch-lifestream/retailhero-uplift/resolve/main/data"
FILES = ["clients", "products", "purchases", "uplift_train", "uplift_test"]

DATE_COLS = {
    "clients": ["first_issue_date", "first_redeem_date"],
    "purchases": ["transaction_datetime"],
}


def download_data(force: bool = False) -> None:
    """원본 파일(.csv.gz)을 data/raw/에 내려받는다. 이미 있으면 건너뛴다."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = RAW_DIR / f"{name}.csv.gz"
        if path.exists() and not force:
            print(f"[skip] {path.name}")
            continue
        print(f"[download] {path.name} ...")
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(f"{BASE_URL}/{name}.csv.gz", context=SSL_CONTEXT) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f)
        tmp.rename(path)
    print("완료")


def load_table(name: str, nrows: int | None = None) -> pd.DataFrame:
    """테이블 하나를 읽는다. purchases는 크기가 커서 nrows로 일부만 읽을 수 있다."""
    if name not in FILES:
        raise ValueError(f"name은 {FILES} 중 하나여야 합니다.")
    return pd.read_csv(
        RAW_DIR / f"{name}.csv.gz",
        parse_dates=DATE_COLS.get(name),
        nrows=nrows,
    )


def load_all(purchases_nrows: int | None = None) -> dict[str, pd.DataFrame]:
    """5개 테이블을 모두 읽어 dict로 반환한다."""
    return {
        name: load_table(name, nrows=purchases_nrows if name == "purchases" else None)
        for name in FILES
    }
