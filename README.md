# H&M Two-Stage Recommender

A two-stage fashion recommender (candidate generation + LightGBM LambdaRank
ranking) built on the H&M Personalized Fashion Recommendations dataset.

**Status:** in progress. Results and write-up are coming soon.

## Goal

Predict which 12 articles each customer will buy in the following week, and
evaluate with MAP@12 (the competition metric) against simple baselines.

## Approach

1. **Baselines:** recent popularity, age-bucket popularity, repurchase, co-purchase
2. **Candidate generation:** repurchase, popularity, co-visitation and a two-tower
   neural retriever with FAISS search
3. **Ranking:** LightGBM LambdaRank over the candidate pool
4. **Cold start:** sentence-encoder embeddings of article text

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The data is not included in this repo. To get it:

1. Create a Kaggle account and accept the rules of the
   [H&M competition](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations).
2. Download `transactions_train.csv`, `customers.csv` and `articles.csv` into `data/raw/`
   with the Kaggle CLI.
3. Convert to Parquet and build the development sample:

```bash
python -m src.data
```

## Project layout

- `src/`: data processing, metrics, baselines, retrieval and ranking code
- `tests/`: unit tests (run with `pytest -q`)
- `notebooks/`: exploration
- `configs/`: split dates and settings
- `reports/`: results tables and write-up

## Results

Coming soon.

## License

MIT