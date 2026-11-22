# AI Usage Log

**Status: DRAFT.** This log has two parts.
- **Part A** records real events from the build session with the AI coding assistant (Claude Code), on 22 Nov 2026. What the AI suggested and how it was checked *in code* is factual. The column **"My own verification"** is left for you: fill it in only after you have checked it yourself.
- **Part B** contains learning prompts you have **not run yet**. Run each one, paste the real answer, and record how you verified it. Do not present Part B entries as completed until you have done this.

---

## Part A: Events from the build session (factual; your verification pending)

### A1. Understanding ALS confidence weighting *(topic: ALS)*
| Field | Entry |
|---|---|
| Date/time | 2026-11-22, Phase 3 |
| Prompt used | Master project prompt, Phase 3: "Implement implicit-feedback ALS… explain confidence weighting and why purchases are not explicit ratings." |
| What AI suggested | Model purchases as preference p=1 with confidence c = 1 + α·w(count) (Hu, Koren & Volinsky 2008); compare count, log1p and binary weightings; base α = 10. |
| How it was checked in code | The installed `implicit` 0.7.3 API was inspected (`inspect.signature`) rather than assumed. Weighting variants were run as controlled experiments A1/A4/A5 (warm MAP@12 0.0068 / 0.0078 / 0.0073), and seed repeats showed seed noise of ±0.0009, so no weighting is clearly better. |
| Correct? | Implementation ran and tests pass. **The choice α = 10 was a starting assumption, not tuned**; α = 40 (A6) was not better. |
| My own verification | *TODO: read Hu et al. 2008 §4 or the implicit docs and confirm c = 1 + α·r in your own words.* |
| What I learned | *TODO* |

### A2. MAP@12 definition *(topic: metrics)*
| Field | Entry |
|---|---|
| Date/time | 2026-11-22, Phase 3 |
| Prompt used | "Implement and test MAP@12, Recall@12, coverage@12, diversity@12." |
| What AI suggested | Kaggle's AP@12 = (1/min(\|A\|,12))·Σ P(k)·rel(k); a hand-computed worked example (2 purchases at ranks 1 and 4 gives AP = 0.75). |
| How it was checked in code | Unit tests in `tests/test_metrics.py`: worked example, empty truth, item outside top-12, denominator capped at 12. All pass. |
| Correct? | Yes, per the tests. |
| My own verification | *TODO: compute AP@12 by hand for one real customer from `results/` and compare.* |
| What I learned | *TODO* |

### A3. Data-leakage check *(topic: debugging / leakage)*
| Field | Entry |
|---|---|
| Date/time | 2026-11-22, Phase 2–3 |
| Prompt used | "Create a chronological train/validation split… ensure no validation interactions appear in training." |
| What AI suggested | A global date cutoff (validation = 16–22 Sep 2020), an assertion in `time_split()`, and building the item index from training data only. |
| How it was checked in code | `assert train.max(t_dat) < val.min(t_dat)`; a test that the matrix total equals the number of training rows; a test that no recommended item was bought in training. 10.5% of validation purchases are of items never seen in training, which confirms the model cannot "see" them. |
| Correct? | Yes for temporal leakage. **Remaining caveat the AI flagged itself:** hyper-parameters were selected on the same validation week, so the selected score is slightly optimistic. |
| My own verification | *TODO* |
| What I learned | *TODO* |

### A4. AI suggestion that was WRONG: first item-item CF *(incorrect → corrected)*
| Field | Entry |
|---|---|
| Date/time | 2026-11-22, Phase 3 |
| What AI suggested | Plain cosine item-item CF (top-100 neighbours). |
| What happened | Warm-customer MAP@12 was only **0.0009**, far below popularity (0.0037), with suspiciously high coverage (59%). Diagnosis: items bought by a single customer get cosine = 1 with everything else in that basket, so rare items dominate. |
| Fix | Added shrinkage (sim = co / (√(nᵢnⱼ) + 10)), which raised warm MAP@12 to **0.0061** (experiment C2). Both runs are kept in the log. |
| My own verification | *TODO* |

### A5. AI suggestion that was WRONG / overruled: baseline choice and grounding checker
| Field | Entry |
|---|---|
| What AI suggested | (a) Only the specified all-weeks popularity baseline; (b) a grounding checker that tests words against all retrieved products together. |
| What happened | (a) The AI then added a *last-week* popularity baseline itself, which **tied ALS** (−0.0006, CI includes 0) and changed the product recommendation. (b) The first checker missed a real hallucination ("Liza Shorts" for a thong; a black dress called "light beige"). It was rewritten to check per product, but manual review still found 6/10 answers with unsupported details, against only 1 auto-flagged. |
| Lesson | Automatic checks are a lower bound; strong baselines and manual review are needed. |
| My own verification | *TODO* |

### A6. AI-generated code bug caught by testing
| Field | Entry |
|---|---|
| What AI suggested | `because_of()` calling `implicit`'s `explain(u, W[u], item)`. |
| What happened | The app crashed (IndexError): `explain()` indexes the passed matrix by user id, and a 1-row matrix needs id 0. Found by the end-to-end browser test; fixed and covered by `test_because_of_returns_a_past_purchase`. |
| My own verification | *TODO* |

---

## Part B: Learning prompts to run yourself (NOT YET RUN)

| # | Topic | Prompt to run | How to verify | AI answer | Correct? | What I changed/learned |
|---|---|---|---|---|---|---|
| B1 | ALS | "Explain implicit-feedback ALS to a product manager in 5 sentences. Why can't I treat a purchase as a 5-star rating?" | Compare with Koren et al. 2009 and Hu et al. 2008; check it mentions confidence and unobserved ≠ dislike. | *(paste)* | *(yes/partly/no)* | |
| B2 | MAP@12 vs Recall@12 | "A customer bought items A and B. My list has A at rank 2 and B at rank 10. Compute AP@12 and Recall@12." | Expected: AP = ½(1/2 + 2/10) = 0.35; Recall = 1.0. Check against `src/evaluation.py`. | | | |
| B3 | Leakage | "Here is my split code [paste `time_split`]. Is there any way validation data leaks into training or model selection?" | It should spot that hyper-parameters were chosen on the validation week. | | | |
| B4 | RAG | "Why can a grounded RAG answer still be wrong?" | Compare with our eval: correct IDs but wrong colour or unsuitable items. | | | |
