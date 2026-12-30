"""Convert raw H&M CSVs to Parquet with integer ids, then build a dev sample."""
from pathlib import Path
from datetime import date, timedelta
import polars as pl

RAW = Path("data/raw")
PROC = Path("data/processed")
SEED = 42
SAMPLE_FRACTION = 0.05


## Training, validation and test weeks for the dev sample. We will use 2 weeks of training data, 1 week of validation data and 1 week of test data.
TRAIN_WEEKS = [date(2020, 8, 26), date(2020, 9, 2)]
VALID_WEEKS = date(2020, 9, 9)
TEST_WEEKS = date(2020, 9, 16)


## Data checks for transactions table
def check_transactions(tx: pl.DataFrame, expected_rows: int) -> None:
    """Raise ValueError if ids are missing or rows were lost."""
    customer_missing = tx["customer_idx"].null_count()
    if customer_missing:
        raise ValueError(f"{customer_missing:,} transactions have no matching customer")

    article_missing = tx["article_idx"].null_count()
    if article_missing:
        raise ValueError(f"{article_missing:,} transactions have no matching article")

    if tx.height != expected_rows:
        raise ValueError(f"Expected {expected_rows:,} transactions, but got {tx.height:,}")


## Convert raw CSVs to Parquet
def convert() -> None:
    PROC.mkdir(parents=True, exist_ok=True)

    ## Read raw CSVs
    customers = pl.read_csv(RAW / "customers.csv").with_row_index("customer_idx")
    articles = pl.read_csv(
        RAW / "articles.csv", schema_overrides={"article_id": pl.Utf8}
    ).with_row_index("article_idx")
    customers.write_parquet(PROC / "customers.parquet")
    articles.write_parquet(PROC / "articles.parquet")

    ## Create transaction table with customer and article IDs
    tx = (
        pl.scan_csv(
            RAW / "transactions_train.csv", schema_overrides={"article_id": pl.Utf8}
        )
        .with_columns(pl.col("t_dat").str.to_date())
        .join(customers.lazy().select("customer_id", "customer_idx"), on="customer_id", how='left')
        .join(articles.lazy().select("article_id", "article_idx"), on="article_id", how='left')
        .select(pl.col("price").cast(pl.Float32),
                pl.col("sales_channel_id").cast(pl.Int8),
                "t_dat", "customer_idx", "article_idx")
        .collect()
    )


    ## Check for missing customer or article IDs in the transactions table
    check_transactions(tx, expected_rows=31_788_324)


    tx.write_parquet(PROC / "transactions.parquet")
    print(f"transactions: {tx.height:,} rows, {tx['t_dat'].min()} to {tx['t_dat'].max()}")


## Create a sample of the transactions for development and testing
def make_sample() -> None:
    tx = pl.read_parquet(PROC / "transactions.parquet")
    customers = pl.read_parquet(PROC / "customers.parquet")

    sample_ids = customers.select("customer_idx").sample(fraction=SAMPLE_FRACTION, seed=SEED)
    sample_ids.write_parquet(PROC / "sample_customers.parquet")

    dev = tx.join(sample_ids, on="customer_idx")
    dev.write_parquet(PROC / "transactions_dev.parquet")
    print(f"dev sample: {dev.height:,} rows, {sample_ids.height:,} customers")


## Create history and week-of dataframes for a given week_start date
def split_week(tx:pl.DataFrame, week_start:date) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (history before week_start, purchases in the 7 days from week_start)."""

    history = tx.filter(pl.col('t_dat') < week_start)
    week = tx.filter(pl.col('t_dat').is_between(week_start, week_start + timedelta(days=6)))
    return history, week


if __name__ == "__main__":
    convert()
    make_sample()