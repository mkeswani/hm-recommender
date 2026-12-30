"""Unit tests for src/data.py script"""
from pathlib import Path
from datetime import date, timedelta
import polars as pl
from src.data import split_week


test_df = pl.DataFrame(
    {
        "t_dat": [
            date(2020, 9, 2),
            date(2020, 9, 8),
            date(2020, 9, 9),
            date(2020, 9, 15),
            date(2020, 9, 16),
        ],
        "customer_idx": [1,1,2,1,2],
        "article_idx": [1,2,3,1,4],
    }
)

def test_split_week():
    week_start = date(2020,9,9)
    history, week_of = split_week(test_df, week_start)
    assert history.height == 2
    assert week_of.height == 2
    assert history['t_dat'].max() < week_start
    assert week_of['t_dat'].min() >= week_start
    assert week_of['t_dat'].max() <= week_start + timedelta(days=6)