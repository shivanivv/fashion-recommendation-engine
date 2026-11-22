# Final Checklist (validated 2026-11-22)

Legend: ✅ **COMPLETE AND TESTED** · 🟡 **IMPLEMENTED BUT NOT FULLY TESTED** · ❌ **NOT COMPLETED**

## Data & research
| Requirement | Status | Evidence |
|---|---|---|
| Inspect dataset schema; don't assume fields | ✅ | all 13 requested article fields present; `detail_desc` missing for 416 of 105,542 articles |
| Chunked loading, recent window, deterministic sample | ✅ | 2M-row chunks; 10 weeks; 30,000 customers, seed 42; rebuild is byte-identical |
| Processed data cached locally | ✅ | `data/processed/*.parquet`, `train_matrix.npz` |
| All requested dataset statistics (incl. sparsity definition) | ✅ | `data/processed/dataset_stats.json`, `docs/research_notes.md` §D |
| Latest H&M annual report verified | ✅ | 2025 report is the latest listed on hmgroup.com (checked 2026-11-22); quotes with page numbers |
| 3–4 industry trends with sources | 🟡 | 4 trends; Fortune/arXiv/H&M verified; McKinsey/Pinterest figures marked ⚠️ (site blocked automated access) |
| Two PM frameworks | 🟡 | Google HEART/GSM + a public PRD example; HEART PDF could not be fetched from this environment, so its summary is from known paper content |
| `docs/research_notes.md`, `docs/product_scope.md` | ✅ | |

## Recommendation engine
| Requirement | Status | Evidence |
|---|---|---|
| Chronological split, no leakage | ✅ | assertion + `test_no_temporal_leakage` |
| Popularity baseline (excl. purchased, no-history handling) | ✅ | exclusion checked for every evaluated customer |
| Item-item cosine CF | ✅ | plus shrinkage variant |
| Implicit ALS (verified `implicit` 0.7.3 API), saved model + mappings | ✅ | `models/als`, `test_saved_als_reloads_and_matches` |
| MAP@12, Recall@12, Coverage@12, Diversity@12 | ✅ | `tests/test_metrics.py` incl. hand-computed example |
| Warm vs cold-start reporting; same customers for all models | ✅ | `results/model_comparison.csv`, `results/segment_analysis.json` |
| ≥ 3–4 controlled experiments, logged | ✅ | 18 runs (4 baselines/CF, 6 ALS one-variable-at-a-time, 8 seed repeats); CSV + MLflow |
| `experiment_results.csv`, `model_comparison.png`, `warm_vs_cold.png` | ✅ | in `results/` (and `results/charts/`) |
| Significance / robustness | ✅ | paired bootstrap CIs, 5 seeds (beyond the brief) |

## RAG assistant
| Requirement | Status | Evidence |
|---|---|---|
| Uses the recommender output; MiniLM embeddings; cosine retrieval | ✅ | `src/rag_assistant.py` |
| LLM (free, local) with clear unavailable state; no credentials | ✅ | transformers/Qwen2.5-1.5B default; Ollama option; `none` mode tested in the browser |
| Grounding checks / ungrounded flag | ✅ | 4 tests built from real model failures |
| 10-question evaluation saved | ✅ | `results/rag_evaluation.csv` (+ pool-50 comparison) |
| Groundedness/relevance rubric scores | 🟡 | scored by the AI assistant against full product text; **needs human review** |
| Ollama backend | 🟡 | "not running" path tested; generation via Ollama not tested (not installed here) |

## App
| Requirement | Status | Evidence |
|---|---|---|
| Launches locally; customer selection, history, warm/cold label | ✅ | Playwright `tests/e2e/app_journey.js` |
| 12 recommendations with name, category, colour, ID, model shown | ✅ | screenshot 01 |
| Ask → answer + evidence; grounding badge | ✅ | screenshot 02 (22 s answer) |
| Transparency section | ✅ | per-item "most influenced by your purchase of …" (ALS `explain`) |
| Missing LLM, no-history customer, invalid ID | ✅ | `tests/e2e/app_edge_cases.js`, screenshots 04–05 |
| Missing product descriptions handled | 🟡 | code path replaces blanks with "No description available."; no test customer exercised it in the browser |

## Product & documentation
| Requirement | Status |
|---|---|
| `docs/product_recommendation.md` (decision, evidence, A/B test, trade-offs, limitations) | ✅ (numbers cross-checked against `results/`) |
| `docs/ai_usage_log.md` (≥4 entries, incl. wrong suggestions) | 🟡 DRAFT: your own verification column and Part B prompts must be filled by you |
| `docs/presentation_guide.md` (8 slides + 18 Q&A) | ✅ |
| README, pinned `requirements.txt`, reproducibility | ✅ full rebuild produced identical stats, matrices and metrics |
| `notebooks/exploration.ipynb` | ✅ executed without errors |

## Not completed / known gaps
- ❌ No separate test week: hyper-parameters were selected on the validation week (documented).
- ❌ Ollama generation path not run end to end.
- ❌ Human review of RAG rubric scores and of the AI-usage log (only you can do this).
