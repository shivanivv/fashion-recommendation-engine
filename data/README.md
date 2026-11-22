# Data

Not committed to git (Kaggle competition terms + size).

## raw/  (download yourself)
Accept the rules at https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules, then:

    kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f transactions_train.csv
    kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f articles.csv
    kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f customers.csv

Unzip into `data/raw/`. Do NOT use "Download all" (~30 GB of images we don't use).

## processed/  (created by `python -m src.data_processing`, ~30 s)
| File | Contents |
|---|---|
| transactions_window.parquet | last 10 weeks, all customers (cache) |
| sample_transactions.parquet | 30,000 sampled customers (seed 42) |
| train.parquet / val.parquet | chronological split; val = 2020-09-16..22 |
| train_matrix.npz | customer x item purchase-count CSR matrix |
| customer_index.parquet / item_index.parquet | row/column index -> original id |
| articles_sample.parquet | metadata + combined `text` for sampled articles |
| dataset_stats.json | all statistics used in docs |

Notes: prices in this dataset are scaled/anonymised; `article_id` is stored as an integer (display zero-padded to 10 digits); 29 sampled articles have no `detail_desc` (replaced by "No description available.").
