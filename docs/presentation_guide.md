# Presentation Guide: 8 slides

All numbers below come from `results/` and `data/processed/dataset_stats.json`. Items marked ⚠️ in `docs/research_notes.md` must be checked before they go on a slide.

---

### Slide 1: Title
**Main message:** H&M AI-Powered Fashion Personalization: recommendations plus a grounded styling assistant, built and evaluated on real H&M data.
- Built on the public H&M Kaggle data (31.8M transactions; we used a 30k-customer sample).
- Three recommenders compared, plus a RAG assistant, plus a working demo.
- Everything runs free on a CPU laptop.

**Visual:** app screenshot (`results/screenshots/01_recommendations.png`) as background.
**Speaker notes:** "I'll show how we scoped the problem, which models won and why, where the AI assistant still falls short, and what I'd recommend shipping."

### Slide 2: Industry and company background
**Main message:** H&M is investing in a more personal digital store; the industry is moving towards AI-assisted discovery.
- H&M FY2025: SEK 228bn net sales, **just over 30% online**, 61 online markets (AR 2025 p.6–7).
- H&M launched an upgraded digital store in 2025 with "improved product pages, recommendations and search", and plans to "integrate AI and data" (AR 2025 p.10–11, 20–21). The algorithm H&M uses is **not** disclosed.
- Trends: AI shopping assistants; visual search; privacy (only about half of consumers are comfortable with purchase-history personalization, Fortune/Qualtrics); returns (up to 30% of online fashion items are returned, Fortune citing McKinsey/BoF).

**Visual:** 4 trend icons with one-line source captions.
**Speaker notes:** Keep "deployed" and "strategy" claims apart. Say: "H&M confirms it has recommendations; it doesn't say how they work. My model is a prototype of that kind of system."

### Slide 3: Project process
**Main message:** Scope first, then data, then baselines before fancy models, then the AI assistant.
- Scope: one primary metric (MAP@12), two guardrails (coverage, diversity), explicit out-of-scope list.
- Data: 10 weeks, 30k customers, time-based split (train to 15 Sep, validate 16–22 Sep 2020). The matrix is **99.975% sparse**; 36.5% of customers are cold-start.
- Models: popularity → item-item CF → ALS. 18 logged runs, 5 seeds, bootstrap CIs.
- RAG: ALS top-12 → MiniLM embeddings → top-4 → local LLM → grounding check.

**Visual:** left-to-right pipeline diagram (the README architecture diagram).
**Speaker notes:** Explain the time-based split: "In real life you predict next week from the past; a random split would let the model see the future."

### Slide 4: Deliverables
**Main message:** A reproducible repository, tracked experiments and a working demo.
- Modular `src/` code, 12 unit tests, 2 browser end-to-end tests.
- Experiments logged to MLflow plus CSV (parameters, seed, split, metrics, runtime).
- Streamlit app: customer → 12 recommendations → ask a question → grounded answer plus evidence → "why these products?".
- Graceful handling of no-history customers, invalid IDs and a missing LLM.

**Visual:** screenshots 01 + 02 side by side, or a live demo.
**Speaker notes:** For a live demo, preload the app (the LLM takes ~25 s to load) and choose the default warm customer. Mention that a grounded answer can still be a bad suggestion; this is shown in the demo itself.

### Slide 5: Recommender results
**Main message:** ALS beats the specified baseline, but recent best-sellers are just as accurate. ALS's real advantage is catalogue coverage.

| | MAP@12 warm | MAP@12 overall | Coverage | Diversity |
|---|---|---|---|---|
| Popularity (all weeks) | 0.0037 | 0.0047 | 0.08% | 0.70 |
| Popularity (last week) | 0.0087 | 0.0083 | 0.08% | 0.75 |
| Item-CF | 0.0061 | 0.0066 | 61.8% | 0.75 |
| ALS | 0.0081 | 0.0083 | 8.0% | 0.67 |

- Hypothesis vs the spec baseline: **supported** (+0.0044, CI +0.0021 to +0.0069).
- Against last-week popularity: **tie** (CI includes 0).
- Cold-start: for customers with 1–2 purchases ALS scores 0.0140 vs 0.0067 (promising, not significant).

**Visual:** `results/charts/model_comparison.png` + `warm_vs_cold.png`.
**Speaker notes:** Why the numbers are small: about 3–4 purchases per customer out of ~20,000 items, and 10.5% of next week's purchases were items never seen in training.

### Slide 6: RAG assistant
**Main message:** Retrieval keeps the LLM honest about *which* products exist, but a small model still adds unsupported details and makes weak suggestions.
- Embeddings: MiniLM turns product text and the question into 384-number vectors; cosine similarity picks the top 4 of the 12.
- Grounding: strict prompt (only listed products, cite IDs); an automatic check for invented IDs and garment/colour words.
- 10-question evaluation: **0 invented IDs**, groundedness 3.6/5, relevance 2.7/5, 6/10 answers with unsupported details (rubric scores by the AI, pending my review).
- Cost and latency: retrieval ~0.17 s, generation ~20 s on CPU, $0 per call.

**Visual:** screenshot 02 + a small table of 2 good and 2 bad answers.
**Speaker notes:** Show the "bras presented as T-shirts" example. It is a retrieval failure: product names contain "T-shirt". It shows why grounding checks are not enough.

### Slide 7: AI usage
**Main message:** AI accelerated the build; tests and strong baselines caught its mistakes.
- Helped with: ALS confidence weighting, MAP@12 implementation and tests, leakage checks.
- Got wrong: plain cosine item-CF (MAP 0.0009 → 0.0061 after shrinkage); a grounding checker that missed hallucinations; an `explain()` index bug.
- Verified by: unit tests, an end-to-end browser test, bootstrap CIs, reading the product text behind every answer.
- *(Fill in from your own Part B prompts in `docs/ai_usage_log.md`.)*

**Visual:** a 3-column table: AI suggested → how checked → outcome.
**Speaker notes:** Only describe verification you actually did yourself.

### Slide 8: Takeaways and recommendation
**Main message:** Ship ALS to a small A/B test against *recent* popularity; improve the assistant before launch.
- A/B: customers with ≥3 purchases, 50/50 randomised per customer, 2–4 weeks. Primary: purchase conversion from recommendations. Guardrails: coverage, diversity, site conversion, latency, returns.
- Next improvements: a hybrid (recent popularity for new customers), recency-weighted ALS, a larger or hosted LLM, human-labelled RAG evaluation.
- Lessons: always beat the *strongest* simple baseline; check that results hold across seeds; "grounded" ≠ "good".

**Visual:** decision box ("Test" / "Improve") + A/B summary.
**Speaker notes:** Offline MAP@12 is a model-selection metric, not proof of business impact; only the A/B test can show that.

---

## Questions I Might Be Asked

1. **Why ALS instead of ratings-based collaborative filtering?** We have no ratings, only purchases. Implicit ALS treats a purchase as "probably likes" with a confidence weight, and treats every non-purchase as a weak zero rather than "unknown". It also scales well on sparse matrices.
2. **Why are purchases implicit feedback?** A purchase shows interest but not satisfaction (it could be a gift or returned). A non-purchase does not mean dislike; the customer may never have seen the item.
3. **Why is the dataset so sparse?** 30,000 customers × 19,857 items = 596M possible pairs, but only 151,741 were bought: 99.975% empty. Each customer buys a handful of items from a huge catalogue.
4. **Why MAP@12?** It is the Kaggle competition metric, it matches a 12-item grid, and it rewards putting bought items *near the top*. Recall@12 ignores order.
5. **Why a time-based split?** Production predicts the future from the past. A random split leaks future behaviour (e.g. trends) into training and inflates scores.
6. **How does item-item CF work?** Two items are similar if the same customers bought both (cosine similarity of their purchase vectors). A customer's score for item j is the sum of the similarities between j and each item they bought. Shrinkage stops items with one shared buyer from looking identical.
7. **What happens to a new customer?** With no purchases there is nothing to personalize from, so we show best-sellers. In our data recent best-sellers work better for them (0.0083 vs 0.0065 for all-time popularity). With 1–2 purchases ALS already does better (0.0140 vs 0.0067), though that is not yet significant.
8. **Why didn't ALS beat recent popularity?** Fashion is trend-driven, and a one-week test window rewards whatever is hot right now. ALS learns longer-term taste. Adding recency weighting or blending in popularity are obvious next steps.
9. **Is the ALS improvement over the spec baseline real?** Yes. The paired bootstrap 95% CI is +0.0021 to +0.0069 on warm customers, and the result holds across 5 random seeds.
10. **What does RAG add?** The recommender chooses *which* products; RAG lets a customer ask in natural language and get an explanation tied to those products, rather than a generic LLM answer about clothes H&M may not sell.
11. **How do embeddings work?** A sentence-transformer maps text to a 384-number vector so that texts with similar meaning have vectors pointing in similar directions. Cosine similarity measures that angle.
12. **How do you prevent hallucinations?** Send only retrieved products, instruct the model to use them only and cite IDs, use greedy decoding, check automatically for invented IDs and garment/colour words, and show the evidence to the user. It reduces errors but does not eliminate them: 6/10 answers still had unsupported details.
13. **Why can offline metrics differ from online results?** Offline we only reward items customers bought *without* seeing our recommendations, while online our recommendations change what they see and buy. Position, UI and novelty effects also matter, so an A/B test is needed.
14. **Why might a more accurate model be less diverse?** Accuracy rewards safe bets: best-sellers or variants of what you already own (14.9% of ALS slots share a name with an owned item). Diversity and coverage are guardrails so the model doesn't narrow what customers see.
15. **Why a 1.5B local model?** It is free, needs no API key and keeps data local. The trade-off is ~20 s answers on CPU and weaker instruction-following. A hosted model would be faster and better at a per-call cost.
16. **How did you choose hyper-parameters, and is that biased?** One variable at a time on the validation week. Because selection and evaluation share that week, the selected score is optimistic. A separate test week would fix that.
17. **What would you improve before production?** Recency-aware ALS or a hybrid with recent popularity; inventory and size availability; precomputed batch recommendations; a stronger LLM with human-labelled evaluation; privacy controls (opt-out, explanation); then the A/B test.
18. **How reproducible is it?** Fixed seed 42, deterministic sampling from sorted IDs, pinned requirements, MLflow plus CSV logs, and a test that retraining reproduces the saved model's recommendations exactly.
