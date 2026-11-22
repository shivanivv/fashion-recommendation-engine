# Product Scope: H&M AI Personalization Studio (MVP)

## Problem statement
H&M sells across 61 online markets, and just over 30% of its SEK 228bn net sales happen online (H&M Group Annual & Sustainability Report 2025). In our 10-week sample of the Kaggle data alone, customers bought **20,679 different articles**. With a catalogue that size, customers struggle to find products that match their taste, their past purchases and the occasion they are shopping for. A generic "best sellers" list shows everyone the same items.

## Target user
Existing H&M online shoppers who have a purchase history. The primary segment is **warm customers**, meaning those with at least 3 training-period purchases (19,064 of our 30,000 sampled customers). Cold-start customers (fewer than 3 purchases) are kept in every evaluation and reported separately. They are not removed.

## Product hypothesis
> For customers with at least three historical purchases, implicit-feedback ALS will outperform the popularity baseline on MAP@12.

This is a **hypothesis to test**, not an assumed result. Item-item collaborative filtering is a third, intermediate comparison.

A secondary feature hypothesis is that a RAG styling assistant can answer occasion questions ("winter wedding?") using **only** the customer's recommended products, with no invented products or attributes.

## Success metrics (offline, on the last 7 days of data: 16–22 Sep 2020)
Notation: for a customer *u*, `R_u` is the ordered list of 12 recommended articles and `A_u` is the set of articles *u* actually bought in the validation week. Only customers with at least one validation purchase are scored, and every model is scored on the same customers.

| Role | Metric | Definition | Plain-language meaning |
|---|---|---|---|
| **Primary** | **MAP@12** | `AP@12(u) = (1 / min(|A_u|,12)) · Σ_{k=1..12} P(k)·rel(k)`, where `rel(k)=1` if the k-th recommendation was bought and `P(k)` is precision of the top k. MAP@12 is the mean of AP@12 over customers. (This is the Kaggle competition metric.) | Did we recommend what they bought, **and near the top**? |
| Reported | Recall@12 | `|R_u ∩ A_u| / |A_u|`, averaged over customers | What share of their actual purchases appeared anywhere in the 12 slots? Ignores rank. |
| Guardrail | Catalogue coverage@12 | `|∪_u R_u| / |training catalogue|` | Does the model use the whole catalogue, or push the same few items to everyone? |
| Guardrail | Intra-list diversity@12 | For each pair of items in `R_u`, dissimilarity = share of 5 attributes that differ (product type, colour group, garment group, graphical appearance, section). This is averaged over all 66 pairs, then over customers. Ranges from 0 (all identical) to 1 (all different). | Is one customer's list varied, or 12 near-identical black jersey tops? |

**Worked example.** A customer bought 2 items in validation week. Our list has one of them at rank 1 and the other at rank 4. AP@12 = (1/2)·(1/1 + 2/4) = 0.75. Recall@12 = 2/2 = 1.0. If the second item were at rank 12 instead, Recall would still be 1.0 but AP would fall to (1/2)·(1 + 2/12) = 0.58. MAP rewards putting the right items **first**.

**Decision rule.** ALS "wins" if its MAP@12 on warm customers beats popularity **and** coverage and diversity do not collapse. A model that is more accurate but recommends only a tiny slice of the catalogue is a product risk, not a win.

RAG success: average groundedness ≥ 4/5, relevance ≥ 3.5/5, and **zero** answers that mention a product outside the retrieved set, measured on 10 test questions.

## Approach (MVP)
1. Popularity baseline: the most-bought items in the training period.
2. Item-item collaborative filtering: cosine similarity between item purchase vectors.
3. Implicit ALS matrix factorisation (`implicit` library) with purchase counts as confidence.
4. RAG assistant: embed the 12 recommended products with `all-MiniLM-L6-v2`, retrieve the top matches for the question by cosine similarity, and have a small local LLM answer using only those products.
5. Streamlit demo that ties the steps together.

## Out of scope
- Production deployment, scaling and monitoring.
- Real-time inventory, size availability or pricing integration.
- Payment and checkout.
- Image-based / visual recommendations (the Kaggle images are not used).
- User authentication and accounts.
- Large-scale distributed training. We use a 30k-customer sample on a CPU-only machine.
- Real, live H&M customer data. We use only the public anonymised Kaggle dataset (2018–2020).
- Production-grade online experimentation. The A/B test is designed, not run.

## Assumptions
- Purchases are the only interaction signal. There are no clicks, views or ratings, so the data is **implicit feedback**.
- The last 7 days of the dataset are a fair proxy for "next week's purchases". One week is short and seasonal, which is a known limitation.
- Kaggle prices are scaled and anonymised, so they are not used as a feature.
