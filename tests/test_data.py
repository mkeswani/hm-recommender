"""Unit tests for src/data.py script"""
import pytest
from datetime import date, timedelta
import polars as pl
from src.data import split_week, check_transactions


split_test_df = pl.DataFrame(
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


cust_null_test_df = pl.DataFrame(
    {'customer_idx':[1,None,2], 
     'article_idx':[1,2,3]
     }
)


art_null_test_df = pl.DataFrame(
    {'customer_idx':[1,2,3], 
     'article_idx':[1,None,3]
     }
)


trans_rows_test_df = pl.DataFrame(
    {'customer_idx':[1,2,3], 
     'article_idx':[1,2,3]
     }
)


## Tests 1 & 2 
## Test that split_week return the correct rows for both the historical data as well as the current_week for purchases
def test_split_week():
    week_start = date(2020,9,9)
    history, week_of = split_week(split_test_df, week_start)
    assert history.height == 2
    assert week_of.height == 2
    assert history['t_dat'].max() < week_start
    assert week_of['t_dat'].min() >= week_start
    assert week_of['t_dat'].max() <= week_start + timedelta(days=6)


## Tests 3 & 4
## Tests that check_transactions raises ValueError when there are missing customer or article IDs in the transactions table
def test_check_transactions_customer_missing():
    with pytest.raises(ValueError, match="customer"):
            check_transactions(cust_null_test_df, expected_rows=3)

def test_check_transactions_article_missing():
    with pytest.raises(ValueError, match="article"):
            check_transactions(art_null_test_df, expected_rows=3)

def test_check_transactions_rows_missing():
    with pytest.raises(ValueError, match="Expected"):
            check_transactions(trans_rows_test_df, expected_rows=4)