"""Memory-efficient loading, sampling, cleaning and splitting of the H&M Kaggle data.

Run:  python -m src.data_processing

Pipeline
1. Stream transactions_train.csv in chunks and keep only the last WINDOW_WEEKS weeks.
2. Deterministically sample N_CUSTOMERS customers active in that window (seed 42).
3. Clean, then split chronologically: the last VAL_DAYS days are validation, everything
   earlier is training (a global time-based split, never a random split of rows).
4. Build integer index mappings (customer -> row, article -> column) from TRAINING data.
5. Save parquet files plus a JSON of dataset statistics to data/processed/.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

# ---- Reproducibility / sampling parameters (documented in the README) ----
SEED = 42
WINDOW_WEEKS = 10        # keep the most recent 10 weeks of transactions
VAL_DAYS = 7             # last 7 days = validation week
N_CUSTOMERS = 30_000     # deterministic customer sample size
COLD_START_THRESHOLD = 3  # < 3 training purchases => cold-start customer
CHUNK_ROWS = 2_000_000

ARTICLE_COLS = [
    "article_id", "prod_name", "product_type_name", "product_group_name",
    "graphical_appearance_name", "colour_group_name", "perceived_colour_value_name",
    "perceived_colour_master_name", "department_name", "index_name", "index_group_name",
    "section_name", "garment_group_name", "detail_desc",
]


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def find_max_date(path: Path) -> pd.Timestamp:
    """The file is sorted by date, but we verify by scanning only the date column."""
    max_d = None
    for ch in pd.read_csv(path, usecols=["t_dat"], chunksize=CHUNK_ROWS):
        m = ch["t_dat"].max()
        max_d = m if max_d is None or m > max_d else max_d
    return pd.Timestamp(max_d)


def load_window(path: Path, start: pd.Timestamp) -> pd.DataFrame:
    """Stream the CSV in chunks; keep only rows with t_dat >= start."""
    dtypes = {"customer_id": "string", "article_id": "int64", "price": "float32",
              "sales_channel_id": "int8"}
    parts, n_read = [], 0
    for ch in pd.read_csv(path, dtype=dtypes, chunksize=CHUNK_ROWS):
        n_read += len(ch)
        ch["t_dat"] = pd.to_datetime(ch["t_dat"])
        ch = ch[ch["t_dat"] >= start]
        if len(ch):
            parts.append(ch)
    df = pd.concat(parts, ignore_index=True)
    print(f"read {n_read:,} rows; kept {len(df):,} rows since {start.date()}")
    return df


def sample_customers(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Deterministic: sort unique ids, then draw with a seeded generator."""
    ids = np.sort(df["customer_id"].unique().astype(str))
    rng = np.random.default_rng(seed)
    n = min(n, len(ids))
    chosen = set(rng.choice(ids, size=n, replace=False))
    return df[df["customer_id"].isin(chosen)].reset_index(drop=True)


def clean_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop rows with missing keys/dates. Duplicate rows are KEPT: in this dataset
    identical rows represent multiple units bought, which is a valid purchase signal."""
    report = {"rows_before_cleaning": int(len(df))}
    df = df.dropna(subset=["customer_id", "article_id", "t_dat"])
    report["rows_after_dropping_missing_keys"] = int(len(df))
    report["exact_duplicate_rows_kept"] = int(df.duplicated().sum())
    report["missing_price"] = int(df["price"].isna().sum())
    return df.sort_values(["t_dat", "customer_id"]).reset_index(drop=True), report


def load_articles(article_ids=None) -> pd.DataFrame:
    """Join article metadata only when needed, for the requested ids only."""
    art = pd.read_csv(RAW / "articles.csv", dtype={"article_id": "int64"})
    cols = [c for c in ARTICLE_COLS if c in art.columns]  # do not assume every field exists
    art = art[cols]
    if article_ids is not None:
        art = art[art["article_id"].isin(set(article_ids))]
    text_cols = [c for c in cols if c != "article_id"]
    art[text_cols] = art[text_cols].fillna("").astype(str)
    return art.reset_index(drop=True)


def article_text(row: pd.Series) -> str:
    """Single text description per product, used for diversity metadata and RAG."""
    parts = [
        row.get("prod_name", ""),
        f"{row.get('product_type_name', '')} ({row.get('product_group_name', '')})",
        f"colour: {row.get('colour_group_name', '')}",
        f"pattern: {row.get('graphical_appearance_name', '')}",
        f"section: {row.get('index_name', '')} / {row.get('section_name', '')}",
        f"garment group: {row.get('garment_group_name', '')}",
        row.get("detail_desc", "") or "No description available.",
    ]
    return ". ".join(p.strip() for p in parts if p and p.strip(" ():/"))


# --------------------------------------------------------------------------------------
# Split + mappings
# --------------------------------------------------------------------------------------
def time_split(df: pd.DataFrame, val_start: pd.Timestamp):
    train = df[df["t_dat"] < val_start].reset_index(drop=True)
    val = df[df["t_dat"] >= val_start].reset_index(drop=True)
    assert train["t_dat"].max() < val["t_dat"].min(), "temporal leakage in split"
    return train, val


def build_mappings(sample: pd.DataFrame, train: pd.DataFrame):
    """Customers: every sampled customer (so cold-start customers are kept).
    Items: only articles seen in TRAINING – models cannot know about unseen items."""
    customers = np.sort(sample["customer_id"].unique().astype(str))
    items = np.sort(train["article_id"].unique())
    cust2idx = {c: i for i, c in enumerate(customers)}
    item2idx = {a: i for i, a in enumerate(items)}
    return customers, items, cust2idx, item2idx


def interaction_matrix(train: pd.DataFrame, cust2idx: dict, item2idx: dict) -> sp.csr_matrix:
    """customer x item CSR matrix of purchase counts (implicit feedback)."""
    g = train.groupby(["customer_id", "article_id"]).size().reset_index(name="n")
    rows = g["customer_id"].astype(str).map(cust2idx).to_numpy()
    cols = g["article_id"].map(item2idx).to_numpy()
    return sp.csr_matrix((g["n"].to_numpy(np.float32), (rows, cols)),
                         shape=(len(cust2idx), len(item2idx)))


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------
def dataset_stats(sample, train, val, X) -> dict:
    per_cust_train = train.groupby("customer_id").size()
    all_customers = sample["customer_id"].unique()
    per_cust_train = per_cust_train.reindex(all_customers, fill_value=0)
    n_pairs = X.nnz
    possible = X.shape[0] * X.shape[1]
    val_custs = set(val["customer_id"].unique())
    warm = set(per_cust_train[per_cust_train >= COLD_START_THRESHOLD].index)
    bins = [0, 1, 3, 5, 10, 20, 50, np.inf]
    labels = ["0", "1-2", "3-4", "5-9", "10-19", "20-49", "50+"]
    dist = pd.cut(per_cust_train, bins=bins, right=False, labels=labels).value_counts().reindex(labels)
    return {
        "sample": {
            "customers": int(sample["customer_id"].nunique()),
            "unique_products": int(sample["article_id"].nunique()),
            "transactions": int(len(sample)),
            "date_min": str(sample["t_dat"].min().date()),
            "date_max": str(sample["t_dat"].max().date()),
            "unique_customer_item_pairs": int(sample.groupby(["customer_id", "article_id"]).ngroups),
        },
        "train": {
            "date_min": str(train["t_dat"].min().date()),
            "date_max": str(train["t_dat"].max().date()),
            "transactions": int(len(train)),
            "customers_with_purchases": int(train["customer_id"].nunique()),
            "unique_products": int(train["article_id"].nunique()),
            "matrix_shape": list(X.shape),
            "unique_customer_item_pairs": int(n_pairs),
            "sparsity": float(1 - n_pairs / possible),
            "avg_purchases_per_customer": float(per_cust_train.mean()),
            "median_purchases_per_customer": float(per_cust_train.median()),
            "avg_purchases_per_active_customer": float(per_cust_train[per_cust_train > 0].mean()),
            "pct_customers_lt3_purchases": float((per_cust_train < COLD_START_THRESHOLD).mean() * 100),
            "purchase_frequency_distribution": {k: int(v) for k, v in dist.items()},
        },
        "validation": {
            "date_min": str(val["t_dat"].min().date()),
            "date_max": str(val["t_dat"].max().date()),
            "transactions": int(len(val)),
            "customers_with_val_purchases": int(len(val_custs)),
            "val_customers_warm_ge3_train": int(len(val_custs & warm)),
            "val_customers_cold_lt3_train": int(len(val_custs - warm)),
            "val_customers_with_zero_train": int(len(val_custs - set(train["customer_id"].unique()))),
            "val_items_unseen_in_train_pct": float((~val["article_id"].isin(set(train["article_id"]))).mean() * 100),
        },
        "customers_with_ge3_train_purchases": int(len(warm)),
    }


# --------------------------------------------------------------------------------------
# Main pipeline + cached loader
# --------------------------------------------------------------------------------------
def run(force: bool = False) -> dict:
    PROC.mkdir(parents=True, exist_ok=True)
    window_path = PROC / "transactions_window.parquet"
    tx_path = RAW / "transactions_train.csv"

    if window_path.exists() and not force:
        window = pd.read_parquet(window_path)
        print(f"loaded cached window: {len(window):,} rows")
    else:
        max_date = find_max_date(tx_path)
        start = max_date - pd.Timedelta(weeks=WINDOW_WEEKS) + pd.Timedelta(days=1)
        window = load_window(tx_path, start)
        window.to_parquet(window_path, index=False)

    max_date = window["t_dat"].max()
    val_start = max_date - pd.Timedelta(days=VAL_DAYS - 1)

    sample = sample_customers(window, N_CUSTOMERS)
    sample, clean_report = clean_transactions(sample)
    train, val = time_split(sample, val_start)
    customers, items, cust2idx, item2idx = build_mappings(sample, train)
    X = interaction_matrix(train, cust2idx, item2idx)

    arts = load_articles(sample["article_id"].unique())
    arts["text"] = arts.apply(article_text, axis=1)

    sample.to_parquet(PROC / "sample_transactions.parquet", index=False)
    train.to_parquet(PROC / "train.parquet", index=False)
    val.to_parquet(PROC / "val.parquet", index=False)
    arts.to_parquet(PROC / "articles_sample.parquet", index=False)
    sp.save_npz(PROC / "train_matrix.npz", X)
    pd.Series(customers, name="customer_id").to_frame().to_parquet(PROC / "customer_index.parquet")
    pd.Series(items, name="article_id").to_frame().to_parquet(PROC / "item_index.parquet")

    stats = dataset_stats(sample, train, val, X)
    stats["params"] = {"seed": SEED, "window_weeks": WINDOW_WEEKS, "val_days": VAL_DAYS,
                       "n_customers_requested": N_CUSTOMERS,
                       "window_rows_all_customers": int(len(window)),
                       "window_customers_all": int(window["customer_id"].nunique()),
                       "val_start": str(val_start.date()),
                       "cold_start_threshold": COLD_START_THRESHOLD}
    stats["cleaning"] = clean_report
    (PROC / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return stats


class Data:
    """Convenience loader for the processed artefacts (used by models, evaluation, app)."""

    def __init__(self, proc: Path = PROC):
        self.train = pd.read_parquet(proc / "train.parquet")
        self.val = pd.read_parquet(proc / "val.parquet")
        self.articles = pd.read_parquet(proc / "articles_sample.parquet")
        self.X = sp.load_npz(proc / "train_matrix.npz").tocsr()
        self.customers = pd.read_parquet(proc / "customer_index.parquet")["customer_id"].to_numpy()
        self.items = pd.read_parquet(proc / "item_index.parquet")["article_id"].to_numpy()
        self.cust2idx = {c: i for i, c in enumerate(self.customers)}
        self.item2idx = {a: i for i, a in enumerate(self.items)}
        self.stats = json.loads((proc / "dataset_stats.json").read_text())
        self.n_train = np.asarray((self.X > 0).sum(axis=1)).ravel()  # unique items per customer
        self.n_train_tx = (self.train.groupby("customer_id").size()
                           .reindex(self.customers, fill_value=0).to_numpy())

    def val_truth(self) -> dict[int, set[int]]:
        """customer row index -> set of article_ids bought in the validation week."""
        g = self.val.groupby("customer_id")["article_id"].apply(set)
        return {self.cust2idx[c]: s for c, s in g.items() if c in self.cust2idx}

    def is_cold(self, uidx: int) -> bool:
        return self.n_train_tx[uidx] < COLD_START_THRESHOLD


if __name__ == "__main__":
    import sys
    run(force="--force" in sys.argv)
