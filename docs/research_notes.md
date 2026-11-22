# Research Notes: AI Personalization for H&M

*Verification legend:* ✅ = I read the primary source myself (text or PDF fetched on 2026-11-22). ⚠️ = figure seen only in a search-engine summary because the primary page was blocked to automated access. Open the link and check a ⚠️ figure before putting it on a slide.

## A. Executive summary
**Company.** H&M Group is one of the world's largest fashion retailers (brands include H&M, COS, Weekday, & Other Stories, Arket and Sellpy). In FY2025 (Dec 2024–Nov 2025) it reported **SEK 228,285m net sales** (−3% in SEK, +2% in local currencies) and an **8.1% operating margin**. It operates in **81 markets, 61 of them with online sales, with ~4,100 stores**, and **"just over 30 percent of sales take place online"** ✅ *(Annual & Sustainability Report 2025, pp. 4–7. This is the latest report on hmgroup.com as of 2026-11-22.)*

**Business problem.** Large, fast-changing catalogues make discovery hard. Even our 10-week, 30k-customer sample contains 20,679 distinct articles, and a typical customer bought only about 4 of them.

**AI opportunity, and what H&M actually says.** These are three different kinds of statement and should be kept apart:
- **Deployed feature (company claim):** "In 2025 we launched our upgraded digital store globally… with improved product pages, recommendations and search functions. This has made the experience more intuitive and personal" ✅ (CEO letter, p. 10–11). **Deployed AI (specific):** "AI-driven forecasting and RFID technology have further improved delivery planning" ✅ (p. 26–27).
- **Strategy (intent):** "we are increasing the integration of AI and data into ongoing operations… make the online experience more personal" ✅ (p. 20–21). Also "understanding each customer better – their style, needs and behaviours" ✅ (p. 28–29).
- **Not stated anywhere:** which recommendation algorithm H&M uses. Our ALS model is a prototype of the *kind* of personalization H&M describes, not a reconstruction of H&M's system.

## B. Industry trends
1. **Conversational / AI-assisted shopping.** H&M itself notes: "Social media and public AI tools today shape customers' buying behaviours and how they absorb information" ✅ (AR 2025, p. 14–15). McKinsey & BoF's *State of Fashion 2026* discusses AI shopping agents ⚠️. A McKinsey luxury survey reports 85% of luxury consumers use an AI assistant to support shopping decisions ⚠️. → *Our RAG stylist is a small, grounded version of this trend.*
2. **Visual and style-based search.** Pinterest uses visual-language models to turn silhouettes, fabrics and colours into searchable attributes. Google Lens, ASOS Style Match and Amazon StyleSnap offer photo-to-product search ⚠️ ([FashionUnited, May 2025](https://fashionunited.com/news/fashion/pinterest-leverages-ai-to-streamline-fashion-e-commerce/2025050765846)). Evidence of sales impact is mixed. → *Out of scope for our MVP; a natural next step using the Kaggle product images.*
3. **Personalization vs privacy.** "Only half are comfortable with companies using their purchase history to create personalized experiences" ✅ ([Fortune, Oct 2024](https://fortune.com/2024/10/24/qualtrics-personalization-privacy-paradox/), reporting Qualtrics survey data). → *Our model uses only purchase history, and the app explains why items are recommended.*
4. **Reducing returns through better fit and style.** "Up to 30 percent of fashion items bought on the internet are sent back," per a late-2024 McKinsey/BoF study ✅ ([Fortune, Feb 2025](https://fortune.com/europe/2025/02/17/ai-powered-selfies-robots-european-retail-returns-crisis)). Zalando's *SizeFlags* uses a Bayesian model, validated with large-scale A/B tests in production, to flag size-and-fit problems ✅ ([Nestler et al., arXiv:2106.03532](https://arxiv.org/abs/2106.03532)). Counter-evidence: a 2025 study found users of a self-reported size finder were *more* likely to return items ⚠️ ([J. Innovation & Knowledge](https://doaj.org/article/37e5d4802f6048b89aa1f73e129fa53d)). → *Our project improves style relevance only. We make no fit or return claims.*

## C. Technical concepts (plain language)
| Concept | One-paragraph explanation |
|---|---|
| Popularity baseline | Recommend the best sellers to everyone, minus items they already own. It is simple, strong in fast fashion, and the bar any model must beat. |
| Item-based CF | Two items are "similar" if the same customers bought both: cosine similarity between their columns in the customer×item matrix. To recommend, add up the similarities to everything the customer bought. |
| Explicit vs implicit feedback | Explicit = stars or ratings (you know likes *and* dislikes). Implicit = behaviour such as purchases. A purchase means "probably likes"; a missing purchase does **not** mean "dislikes". The customer may simply never have seen the item. |
| ALS matrix factorisation | Learn a short vector (e.g. 64 numbers) for each customer and each item so that their dot product predicts preference. Hu, Koren & Volinsky's implicit version gives every observed purchase a **confidence** `1 + α·count` and treats all unobserved pairs as weak zeros. "Alternating least squares" solves for user vectors with items fixed, then item vectors with users fixed, and repeats. |
| Cold start | A customer (or item) with little or no history has no learned vector worth trusting. CF cannot personalise for them, so we fall back to popularity. |
| Recall@12 | Of the things the customer actually bought next week, what fraction appeared in our 12? |
| MAP@12 | Like recall, but rewards ranking the bought items *higher*. Averages precision at each rank where a hit occurs (Kaggle's metric). |
| Coverage | Share of the catalogue that appears in *anyone's* top 12. Low coverage = everyone sees the same items. |
| Diversity | How different the 12 items in one list are from each other (we use metadata attributes). |
| Embeddings & similarity search | A sentence-transformer turns text into a 384-number vector; similar meanings → nearby vectors. Cosine similarity finds the products closest to a question. |
| RAG | Retrieval-Augmented Generation: retrieve relevant facts first, then let the LLM write an answer **only from those facts**. |
| Hallucination & grounding | A hallucination is a fluent but unsupported statement (invented product, colour or fabric). Grounding means every claim can be traced to retrieved context; we check product mentions automatically. |
| Experiment tracking | Log every run's parameters, seed, data split, metrics and runtime (MLflow plus CSV) so results can be reproduced and compared fairly. |

## D. Dataset statistics (computed from our processed sample: `data/processed/dataset_stats.json`)
Source: H&M Personalized Fashion Recommendations (Kaggle). The full file has 31,788,324 transaction rows (2018-09-20 → 2020-09-22) and 105,542 articles. We kept the last **10 weeks** (2,762,872 rows, 437,365 customers), then sampled **30,000 customers** deterministically (seed 42).

| Statistic | Value |
|---|---|
| Customers in sample | 30,000 |
| Unique products purchased (sample) | 20,679 |
| Transactions (sample) | 188,283 |
| Date range | 2020-07-15 → 2020-09-22 |
| Train / validation split | train 2020-07-15 → 2020-09-15 (171,142 tx) · validation 2020-09-16 → 2020-09-22 (17,141 tx) |
| Unique customer–item pairs (train) | 151,741 |
| Train matrix shape | 30,000 customers × 19,857 items |
| **Sparsity (train matrix)** | **99.975%** |
| Avg / median training purchases per customer | 5.70 / 4 |
| Customers with < 3 training purchases (cold-start) | 36.5% (10,936; 1,711 of them have 0) |
| Purchase-frequency distribution (training transactions) | 0: 1,711 · 1–2: 9,225 · 3–4: 6,588 · 5–9: 7,514 · 10–19: 3,800 · 20–49: 1,083 · 50+: 79 |
| Customers with validation purchases | 4,781 (2,428 warm, 2,353 cold-start, 1,711 with no training history) |
| Validation purchases of items never seen in training | 10.5% (no CF model can recommend these) |

*Sparsity* = 1 − (observed unique customer–item purchase pairs ÷ possible pairs) = 1 − 151,741 ÷ (30,000 × 19,857). It describes how empty the **sampled customer×item matrix** is: 99.975% of possible customer–item combinations were never bought. It is *not* the share of missing rows in the transaction file. Note also that 15,908 transaction rows are exact duplicates. In this dataset that means several units were bought, so they are kept as higher purchase counts.

## E. Technical references
- Koren, Y., Bell, R., & Volinsky, C. (2009). *Matrix Factorization Techniques for Recommender Systems.* IEEE Computer, 42(8), 30–37.
- Hu, Y., Koren, Y., & Volinsky, C. (2008). *Collaborative Filtering for Implicit Feedback Datasets.* ICDM. (The confidence-weighting model used by `implicit` ALS.)
- `implicit` library documentation: https://implicit.readthedocs.io/ (we use v0.7.3, and checked its API directly in code).
- Sentence-Transformers / SBERT: https://www.sbert.net/ (model `sentence-transformers/all-MiniLM-L6-v2`).
- H&M Personalized Fashion Recommendations dataset: https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data
- H&M Group Annual & Sustainability Report 2025: https://hmgroup.com/investors/annual-and-sustainability-report/

## F. Product-management research
| | **Google HEART + Goals-Signals-Metrics** (Rodden, Hutchinson & Fu, CHI 2010, ["Measuring the User Experience on a Large Scale"](https://research.google.com/pubs/archive/36299.pdf))* | **Worked PRD example** ([Scaler PRD template, billing feature](https://www.scaler.com/blog/?p=14409)) ⚠️ |
|---|---|---|
| User problem | Teams track generic traffic numbers that don't reflect whether users succeed. | Customers churn involuntarily when card payments fail. |
| Primary success metric | Choose a small set from Happiness, Engagement, Adoption, Retention, Task success. Each metric comes from a Goal → Signal → Metric chain. | Involuntary churn 4.1% → < 2.0% within two billing cycles. |
| Guardrails | Not every HEART category is a goal; others are monitored so they don't degrade. Normalise for user growth. | Checkout completion may not drop by more than 1 point. |
| Scope exclusions | Explicitly choose which categories *not* to measure. | Explicit "non-goals" section. |

*\*HEART PDF redirects to a host blocked in this environment, so the summary reflects the widely known paper content plus search summaries. Open the PDF to confirm before quoting it.*

**How these shaped our scope.** From the PRD pattern: **one primary metric** (MAP@12), with **guardrails we promise not to break** (coverage@12, diversity@12) and an explicit out-of-scope list. From HEART/GSM: our *goal* is product discovery; the *signal* is customers buying recommended items; the offline *metric* is MAP@12, and the online metric in the A/B test is recommendation click-through / conversion. Offline and online metrics are kept separate.
