# H&M AI Personalization Studio

A laptop-friendly prototype of AI fashion personalization built on the public **H&M Personalized Fashion Recommendations** Kaggle dataset. It recommends 12 products per customer with collaborative filtering (implicit ALS) and adds a **RAG styling assistant** that answers occasion questions ("What could I wear to a winter wedding?") using only products retrieved from the customer's recommendations.

> Student project. Not affiliated with H&M Group. No product images are used.

## Business problem
H&M sells in 61 online markets, and just over 30% of its SEK 228bn sales are online (*Annual & Sustainability Report 2025*). Large, fast-moving catalogues make discovery hard. Our 10-week sample alone contains 20,679 distinct purchased articles. Personalization aims to surface relevant items for each customer. See `docs/research_notes.md` and `docs/product_scope.md`.

## Architecture
```
transactions_train.csv ──► data_processing.py ──► train / val parquet + customer×item CSR matrix
 (31.8M rows, chunked)       10 weeks, 30k customers (seed 42), split at 2020-09-16
                                         │
                       recommenders.py ◄─┘  Popularity · Item-item CF · implicit ALS
                                         │
             evaluation.py / experiments.py  MAP@12 · Recall@12 · Coverage@12 · Diversity@12
                                         │   (CSV + MLflow, bootstrap CIs, charts)
                         models/als  ◄────┘
                              │
 question ─► rag_assistant.py: ALS top-12 ─► MiniLM embeddings ─► cosine top-4 ─► local LLM
                              │                                     (Qwen2.5-1.5B) ─► grounding check
                              ▼
                          app.py (Streamlit)
```

| Path | Purpose |
|---|---|
| `src/data_processing.py` | chunked loading, deterministic sampling, cleaning, time split, matrix, stats |
| `src/recommenders.py` | `PopularityRecommender`, `ItemCFRecommender`, `ALSRecommender` (+ save/load, explanations) |
| `src/evaluation.py` | metric implementations |
| `src/experiments.py`, `src/charts.py` | all experiments, logging, model selection, charts |
| `src/rag_assistant.py` | retrieval, LLM backends, grounding checks |
| `src/rag_evaluation.py` | 10-question RAG evaluation |
| `app.py` | Streamlit demo |
| `tests/` | pytest unit tests + Playwright end-to-end tests (`tests/e2e/`) |
| `docs/` | research notes, scope, product recommendation, AI usage log, presentation guide |
| `results/` | experiment CSVs, charts, RAG evaluation, screenshots |

## Setup
```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Tested on Python 3.13, CPU only (4 vCPU, 15 GB RAM). Peak memory is a few GB.

**Data** (Kaggle account required; accept the competition rules first). See `data/README.md`:
```bash
kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f transactions_train.csv
kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f articles.csv
kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f customers.csv
# unzip all three into data/raw/
```

## Reproduce
```bash
python -m src.data_processing          # ~30 s → data/processed/ + dataset_stats.json
python -m src.experiments              # ~2 min → results/, models/als, mlflow.db
python -m pytest -q tests              # unit tests (12)
python -m src.rag_evaluation run 12    # ~4 min, needs the LLM (downloads ~3 GB on first run)
python -m src.rag_evaluation report 12 # merges manual rubric scores → results/rag_evaluation.csv
streamlit run app.py                   # http://localhost:8501
mlflow ui --backend-store-uri sqlite:///mlflow.db   # optional: browse experiment runs
```
End-to-end browser tests (app must be running): `node tests/e2e/app_journey.js` and `node tests/e2e/app_edge_cases.js` (Playwright).

**Fixed parameters**
| Parameter | Value |
|---|---|
| Random seed | 42 (sampling, ALS, bootstrap) |
| Data window | last 10 weeks: 2020-07-15 → 2020-09-22 |
| Customer sample | 30,000 of 437,365 active customers (seeded draw from sorted IDs) |
| Train / validation | train ≤ 2020-09-15; validation 2020-09-16 → 2020-09-22 |
| Cold-start definition | < 3 training purchases |
| Selected ALS | 64 factors, regularization 0.01, α = 10, 15 iterations, count weights, seed 42 |
| Item-CF | cosine, top-100 neighbours, shrinkage 10 |
| RAG | `all-MiniLM-L6-v2`, top-4 of 12, `Qwen2.5-1.5B-Instruct`, greedy decoding, ≤160 new tokens |

## LLM options
| `LLM_BACKEND` | What it does |
|---|---|
| `transformers` (default) | runs `Qwen/Qwen2.5-1.5B-Instruct` locally on CPU (free, ~20 s per answer); override with `LLM_MODEL` |
| `ollama` | uses a local Ollama server (`OLLAMA_HOST`, `OLLAMA_MODEL`, default `qwen2.5:1.5b`) |
| `none` | retrieval only; the app clearly states that no AI text was generated |

No API keys are used or stored. A template is never shown as an LLM answer.

## Evaluation methodology
- **Split:** global time-based split. Train on earlier weeks and evaluate on the final 7 days, as you would in production. Customers are never randomly split.
- **Population:** all 4,781 sampled customers with a validation purchase. Every model is scored on the same customers, and results are reported for warm (≥3 purchases) and cold-start customers separately.
- **Metrics:** MAP@12 (primary), Recall@12, catalogue coverage@12 and intra-list diversity@12 (guardrails). Definitions with a worked example are in `docs/product_scope.md`.
- **Robustness:** paired bootstrap 95% CIs (2,000 resamples) and 5 seeds for the top ALS configs.
- **RAG:** 10 questions × 10 different warm customers. Article-ID and garment/colour grounding checks run automatically. 1–5 groundedness and relevance rubric scores were assigned by the AI assistant and are **pending human review**.

## Results (validation week, 4,781 customers)
| Model | MAP@12 | MAP@12 warm | MAP@12 cold | Recall@12 | Coverage@12 | Diversity@12 |
|---|---|---|---|---|---|---|
| Popularity, all weeks (spec baseline) | 0.0047 | 0.0037 | 0.0058 | 0.0145 | 0.08% | 0.700 |
| Popularity, last week | 0.0083 | 0.0087 | 0.0079 | 0.0229 | 0.08% | 0.751 |
| Item-item CF | 0.0066 | 0.0061 | 0.0070 | 0.0168 | 61.8% | 0.747 |
| **ALS** | **0.0083** | 0.0081 | **0.0085** | 0.0214 | 8.0% | 0.666 |

- ALS significantly beats the specified all-weeks popularity baseline on warm customers (+0.0044, 95% CI +0.0021 to +0.0069).
- It **ties** last-week popularity (−0.0006, CI −0.0038 to +0.0027), while covering about 100× more of the catalogue.

![model comparison](results/charts/model_comparison.png)
![warm vs cold](results/charts/warm_vs_cold.png)

**RAG (12-product pool):** groundedness 3.6/5, relevance 2.7/5, 6/10 answers with unsupported details, 0 invented article IDs, ~22 s per answer on CPU.

**Decision:** ship ALS recommendations to a small A/B test group against last-week popularity, and improve the RAG assistant before shipping. See `docs/product_recommendation.md`.

## Known limitations
- Hyper-parameters were selected on the validation week (no separate test week), so the selected score is slightly optimistic. One September week is not representative of all seasons.
- Purchases are the only signal: no clicks, views, returns, sizes or inventory. 10.5% of validation purchases are items never seen in training, which no collaborative-filtering model can predict.
- The 1.5B local LLM is slow on CPU and adds unsupported details. The automatic grounding checker misses many of them, and rubric scores need human review.
- 30k-customer sample; results are not tuned or validated at full scale.
