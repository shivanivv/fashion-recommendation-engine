# Product Recommendation: H&M AI Personalization Studio

## A. Decision
**Recommendations (ALS): ship to a small test group.** Run a controlled A/B test against the *strongest* popularity baseline, not the weakest.
**Styling assistant (RAG): improve before shipping.** It does not invent products, but its answers are too often unsuitable and contain unsupported details.

## B. Evidence (all numbers are offline results from `results/`; none are from an online test)
**Recommender:** validation week 16–22 Sep 2020, 4,781 customers. "Warm" = at least 3 training purchases (2,428 customers).

| Model | MAP@12 overall | MAP@12 warm | MAP@12 cold | Recall@12 | Coverage@12 | Diversity@12 |
|---|---|---|---|---|---|---|
| Popularity, all 9 training weeks (spec baseline) | 0.0047 | 0.0037 | 0.0058 | 0.0145 | 0.08% | 0.700 |
| Popularity, last training week only | 0.0083 | 0.0087 | 0.0079 | 0.0229 | 0.08% | 0.751 |
| Item-item CF (cosine + shrinkage) | 0.0066 | 0.0061 | 0.0070 | 0.0168 | 61.8% | 0.747 |
| **ALS** (64 factors, reg 0.01, α 10) | 0.0083 | 0.0081 | 0.0085 | 0.0214 | 8.0% | 0.666 |

- **Hypothesis supported against the specified baseline.** On warm customers ALS beats all-time popularity by +0.0044 MAP@12 (paired bootstrap 95% CI +0.0021 to +0.0069).
- **No accuracy win over recent popularity.** Against last week's best-sellers the difference is −0.0006 (CI −0.0038 to +0.0027), a statistical tie. Fashion demand is strongly recency-driven.
- **ALS's real advantage is breadth.** It shows customers about 100× more of the catalogue (8.0% vs 0.08% coverage) at equal accuracy. The cost is lower within-list diversity (0.666 vs 0.751). Part of the reason: 14.9% of ALS slots have the same product name as something the customer already bought (mostly colour variants), against 0.5% for popularity.
- **Seed variance matters.** Across 5 seeds, warm MAP@12 is 0.0088 ± 0.0005 (64 factors) vs 0.0080 ± 0.0009 (32 factors). Most other hyper-parameter changes were within this noise.
- **Cold-start** (`results/segment_analysis.json`). 36.5% of sampled customers have fewer than 3 training purchases. Splitting the cold-start group:
  - **1–2 purchases (n = 642):** ALS 0.0140 vs recent popularity 0.0067. Promising but **not significant** (CI −0.0004 to +0.0153).
  - **0 purchases (n = 1,711):** ALS falls back to *all-time* popularity (0.0065), which is worse than *recent* popularity (0.0083).
  - **Suggested hybrid:** ALS for anyone with at least 1 purchase, recent popularity otherwise. It scores MAP@12 0.0090 vs 0.0083 for recent popularity alone, again not significant (CI −0.0013 to +0.0027). Worth testing, not yet proven.
- **Ceiling.** 10.5% of validation purchases were items never seen in training, so no collaborative-filtering model can recommend them.

**RAG assistant:** 10 questions, Qwen2.5-1.5B-Instruct on CPU. Scores use the rubric in `src/rag_evaluation.py`, **scored by the AI assistant and pending human review**.

| Retrieval pool | Avg groundedness | Avg relevance | Answers with unsupported details | Invented article IDs | Avg latency |
|---|---|---|---|---|---|
| Customer's 12 recommendations (spec) | 3.6 / 5 | 2.7 / 5 | 6 / 10 | 0 / 10 | 22.1 s |
| Top-50 ALS candidates | 3.7 / 5 | 3.0 / 5 | 6 / 10 | 0 / 10 | 18.8 s |

The answers never invented an article ID. Typical problems were unsupported functional claims ("keeps you warm"), one wrong colour, bras presented as T-shirts, and weak matches that were not acknowledged. The automatic checker caught only 1–2 of the 6 problem answers per run, so human review remains essential. The 10-question difference between pools is too small to be conclusive.

## C. Proposed A/B test
| | |
|---|---|
| **Hypothesis** | Personalized ALS recommendations improve product discovery compared with the existing popularity-based experience. |
| **Control** | Popularity recommendations, **recomputed weekly from the last 7 days** (the strongest baseline offline). |
| **Treatment** | ALS recommendations (retrained weekly). Customers without history fall back to the same recent-popularity list as control, so the test isolates the effect of personalization. |
| **Target / unit** | Logged-in online customers with ≥ 3 historical purchases; randomised **per customer** (50/50, hashed customer ID) so each person sees one experience. |
| **Primary metric** | Offline: MAP@12, used only to choose the model. Online: **purchase conversion from the recommendation module per exposed customer** (secondary: recommendation click-through rate). |
| **Guardrails** | Catalogue coverage of items shown; recommendation diversity; overall site conversion and revenue per visitor (must not fall); p95 recommendation latency (offline ALS scoring is 0.28 ms per customer, so the budget is set by serving infrastructure); return rate of items bought from recommendations; customer complaints and opt-outs. |
| **Duration** | At least 2 full weeks (weekday/weekend cycle); ideally 4 because fashion demand is seasonal. Fix the sample size and end date in advance; no early peeking. |
| **Sample size** | Depends on baseline conversion, which we do not have. *Illustrative only:* with a 2% baseline and a 5% relative lift to detect (α = 0.05, power 0.8), n ≈ 16·p(1−p)/δ² ≈ 16 × 0.0196 / 0.001² ≈ **314,000 customers per arm**. |
| **Ship if** | Primary metric improves with a CI excluding zero **and** no guardrail degrades beyond its pre-agreed threshold. |
| **Stop / roll back if** | Guardrails breach (e.g. site conversion down, latency over budget) or the effect is flat after the planned duration. Flat but with much higher coverage → a product decision about whether breadth (exposing more of the catalogue) is worth it. |

## D. Product trade-offs
- **Relevance vs diversity.** Recent best-sellers are as accurate offline and more varied within a list, but every customer sees the same 12 items. ALS spreads exposure across the catalogue at lower within-list variety.
- **Personalization vs cold start.** Over a third of customers cannot be personalized meaningfully. A hybrid (popularity for new customers, ALS once history exists) is the practical answer.
- **Accuracy vs computation and latency.** ALS trains in ~4 s on this 30k sample and scores in under 1 ms per customer. Item-CF is cheaper still, but less accurate. At full scale ALS needs batch retraining and precomputed recommendations.
- **LLM quality vs inference cost.** A free 1.5B local model costs nothing per call but takes ~20 s on CPU and produces unsupported details. Larger hosted models would likely be more accurate and faster, at a per-call cost and with data-sharing considerations. Retrieval itself (~170 ms) is cheap.
- **Personalization vs privacy.** We use purchase history only and show a "why these products?" explanation. Per Qualtrics/Fortune, only about half of consumers are comfortable with purchase-history personalization, so transparency and opt-out matter.

## E. Limitations
1. **Offline evaluation on one week.** Configurations were selected and evaluated on the same validation week (no separate test week), so the selected ALS score is slightly optimistic. One September week also does not represent seasonal shifts.
2. **Sample and signal.** We used 30,000 customers over 10 weeks with purchases only, no clicks, views or returns. MAP@12 only counts items customers actually bought, so it cannot reward good recommendations they never saw.
3. **The RAG evaluation is small and not independently scored.** It covers 10 questions, rubric scores from an AI assistant pending human review, and a heuristic grounding checker that misses many errors.
