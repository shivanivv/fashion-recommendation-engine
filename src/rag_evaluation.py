"""10-question RAG evaluation.

Step 1 (automatic):  python -m src.rag_evaluation run      -> results/rag_raw_outputs.json
Step 2 (manual):     rubric scores written to results/rag_manual_scores.json after reading answers
Step 3 (merge):      python -m src.rag_evaluation report   -> results/rag_evaluation.csv + summary

Rubric (1-5)
Groundedness: 5 = every product and attribute traceable to the retrieved product text
              4 = grounded, only generic styling language ("elegant", "versatile")
              3 = one unsupported attribute or one item not in the retrieved set
              2 = several unsupported details
              1 = mostly invented / ignores the retrieved products
Relevance:    5 = directly answers the question with suitable products
              4 = answers with reasonable products
              3 = partial answer, or products weak but limitation acknowledged
              2 = products poorly suited and limitation NOT acknowledged
              1 = no answer / off-topic
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.data_processing import ROOT, SEED

RESULTS = ROOT / "results"
QUESTIONS = [
    "What could I wear to a winter wedding?",
    "Suggest a casual weekend outfit.",
    "What would work for a summer holiday?",
    "I need something suitable for a business meeting.",
    "Suggest a comfortable everyday look.",
    "What should I wear to the gym?",
    "I'm going to a birthday party tonight, any ideas?",
    "What can I wear on a rainy autumn day?",
    "Suggest something cosy for a night in.",
    "What would be good for a first date at a restaurant?",
]


def pick_customers(d, n=10):
    """Deterministic: warm customers with >= 5 training purchases, seeded draw."""
    pool = np.array([c for c, k in zip(d.customers, d.n_train_tx) if k >= 5])
    return list(np.random.default_rng(SEED).choice(pool, size=n, replace=False))


def run(pool_size: int = 12, tag: str = "pool12"):
    from src.rag_assistant import build_default_assistant, fmt_id
    a = build_default_assistant()
    if a.llm is None:
        sys.exit(f"Cannot run evaluation without an LLM: {a.llm_status}")
    out = []
    for q, cust in zip(QUESTIONS, pick_customers(a.d)):
        r = a.ask(cust, q, pool_size=pool_size)
        out.append({
            "question": q, "customer_id": cust, "pool_size": pool_size, "llm": a.llm_status,
            "retrieved": [{"article_id": fmt_id(x.article_id), "prod_name": x.prod_name,
                           "type": x.product_type_name, "colour": x.colour_group_name,
                           "similarity": round(float(x.similarity), 3)} for x in r.retrieved.itertuples()],
            "max_similarity": round(float(r.retrieved["similarity"].max()), 3),
            "answer": r.answer, "latency_s": r.latency_s, "auto": r.grounding,
        })
        print(f"[{len(out)}/10] {q} ({r.latency_s}s) grounded={r.grounding.get('grounded')}", flush=True)
    path = RESULTS / f"rag_raw_outputs_{tag}.json"
    path.write_text(json.dumps(out, indent=2))
    print("saved", path)


def report(tag: str = "pool12"):
    raw = json.loads((RESULTS / f"rag_raw_outputs_{tag}.json").read_text())
    scores_path = RESULTS / f"rag_manual_scores_{tag}.json"
    scores = json.loads(scores_path.read_text()) if scores_path.exists() else {}
    rows = []
    for i, r in enumerate(raw, 1):
        s = scores.get(str(i), {})
        auto = r["auto"]
        rows.append({
            "q_no": i, "question": r["question"], "customer_id": r["customer_id"][:12] + "…",
            "retrieved_products": "; ".join(f"{p['article_id']} {p['prod_name']} ({p['type']}, {p['colour']}, sim {p['similarity']})"
                                            for p in r["retrieved"]),
            "max_similarity": r["max_similarity"],
            "generated_answer": r["answer"],
            "groundedness_score": s.get("groundedness"),
            "relevance_score": s.get("relevance"),
            "unsupported_detail_flag": bool(auto.get("ungrounded_ids") or auto.get("unsupported_terms")
                                            or auto.get("misattributed_terms") or s.get("manual_unsupported")),
            "auto_ungrounded_ids": ";".join(auto.get("ungrounded_ids", [])),
            "auto_unsupported_terms": ";".join(auto.get("unsupported_terms", [])),
            "auto_misattributed_terms": ";".join(auto.get("misattributed_terms", [])),
            "auto_grounded": auto.get("grounded"),
            "manual_unsupported_details": s.get("manual_unsupported", ""),
            "score_rationale": s.get("rationale", ""),
            "scorer": scores.get("_scorer", "NOT SCORED"),
            "latency_s": r["latency_s"], "llm": r["llm"], "pool_size": r["pool_size"],
        })
    df = pd.DataFrame(rows)
    name = "rag_evaluation.csv" if tag == "pool12" else f"rag_evaluation_{tag}.csv"
    df.to_csv(RESULTS / name, index=False)
    summary = {
        "n_questions": len(df), "pool_size": int(df["pool_size"].iloc[0]), "llm": df["llm"].iloc[0],
        "avg_groundedness": float(pd.to_numeric(df["groundedness_score"]).mean()),
        "avg_relevance": float(pd.to_numeric(df["relevance_score"]).mean()),
        "answers_with_unsupported_details": int(df["unsupported_detail_flag"].sum()),
        "answers_auto_flagged": int((~df["auto_grounded"].astype(bool)).sum()),
        "answers_with_invented_article_ids": int((df["auto_ungrounded_ids"] != "").sum()),
        "avg_latency_s": float(df["latency_s"].mean()),
        "weak_retrieval_questions(max_sim<0.15)": int((df["max_similarity"] < 0.15).sum()),
        "scorer": df["scorer"].iloc[0],
    }
    (RESULTS / f"rag_summary_{tag}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    pool = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    tag = f"pool{pool}"
    run(pool, tag) if cmd == "run" else report(tag)
