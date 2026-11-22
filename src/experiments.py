"""Run all controlled experiments, log them, make charts, save the selected ALS model.

Run:  python -m src.experiments

Every run is evaluated on the same 4,781 validation customers. ALS experiments change ONE
variable at a time relative to the base config (32 factors, reg 0.01, alpha 10, count weights).
Logging: results/experiment_results.csv (always) + local MLflow (sqlite:///mlflow.db) if it works.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_processing import Data, ROOT, SEED
from src.evaluation import DiversityScorer, evaluate, summarise
from src.recommenders import ALSRecommender, ItemCFRecommender, PopularityRecommender

RESULTS = ROOT / "results"
CHARTS = RESULTS / "charts"
MODELS = ROOT / "models"

ALS_BASE = dict(factors=32, regularization=0.01, alpha=10.0, iterations=15, weighting="count", seed=SEED)


def experiment_grid(d: Data):
    # popularity computed from the LAST 7 days of training only (2020-09-09..15)
    last = d.train[d.train["t_dat"] >= d.train["t_dat"].max() - pd.Timedelta(days=6)]
    recent = (last["article_id"].map(d.item2idx).value_counts()
              .reindex(range(len(d.items)), fill_value=0).to_numpy())
    grid = [
        ("B1", "popularity", "Popularity (all 9 training weeks) - spec baseline",
         lambda: PopularityRecommender(), {"window": "all_train"}),
        ("B2", "popularity", "Popularity (last training week only)",
         lambda: PopularityRecommender(item_counts=recent), {"window": "last_7_days"}),
        ("C1", "item_cf", "Item-item cosine CF, top-100 neighbours",
         lambda: ItemCFRecommender(100, 0.0), {"k_neighbours": 100, "shrink": 0.0}),
        ("C2", "item_cf", "Item-item cosine CF + shrinkage 10",
         lambda: ItemCFRecommender(100, 10.0), {"k_neighbours": 100, "shrink": 10.0}),
    ]
    als_variants = [
        ("A1", "ALS base: 32 factors, reg 0.01, count weights", {}),
        ("A2", "ALS: 64 factors (vs A1)", {"factors": 64}),
        ("A3", "ALS: reg 0.1 (vs A1)", {"regularization": 0.1}),
        ("A4", "ALS: binary weights - repeats ignored (vs A1)", {"weighting": "binary"}),
        ("A5", "ALS: log1p weights (vs A1)", {"weighting": "log"}),
        ("A6", "ALS: alpha 40 (vs A1)", {"alpha": 40.0}),
    ]
    for rid, desc, change in als_variants:
        p = {**ALS_BASE, **change}
        grid.append((rid, "als", desc, (lambda p=p: ALSRecommender(**p)), p))
    for s in (1, 2, 3, 4):  # seed robustness: base config vs 64 factors
        for rid, extra in (("A1", {}), ("A2", {"factors": 64})):
            p = {**ALS_BASE, **extra, "seed": s}
            grid.append((f"{rid}-seed{s}", "als", f"{rid} config, seed {s} (robustness check)",
                         (lambda p=p: ALSRecommender(**p)), p))
    return grid


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot=2000, seed=SEED):
    """95% CI of mean(a - b) over customers (paired, same customers)."""
    rng = np.random.default_rng(seed)
    diff = a - b
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def setup_mlflow():
    try:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
        mlflow.set_experiment("hm-personalization")
        return mlflow
    except Exception as e:  # never let tracking break the experiments
        print("MLflow unavailable, CSV only:", e)
        return None


def main():
    RESULTS.mkdir(exist_ok=True); CHARTS.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    d = Data()
    div = DiversityScorer(d.articles, d.items)
    mlflow = setup_mlflow()
    split_info = {"train": f"{d.stats['train']['date_min']}..{d.stats['train']['date_max']}",
                  "val": f"{d.stats['validation']['date_min']}..{d.stats['validation']['date_max']}",
                  "n_customers_sample": d.stats["sample"]["customers"],
                  "n_val_customers": d.stats["validation"]["customers_with_val_purchases"]}
    rows, per_user, fitted = [], {}, {}
    for rid, model_name, desc, factory, params in experiment_grid(d):
        run_id = f"{rid}-{uuid.uuid4().hex[:6]}"
        t0 = time.time()
        row = {"run_id": run_id, "exp": rid, "model": model_name, "description": desc,
               "params": json.dumps(params), "seed": params.get("seed", SEED),
               "train_period": split_info["train"], "val_period": split_info["val"],
               "n_val_customers": split_info["n_val_customers"]}
        try:
            m = factory().fit(d.X)
            pu = evaluate(m, d, diversity=div)
            row.update(summarise(pu, d.X.shape[1]))
            row["popular_fill_share"] = m.filled_slots / max(m.total_slots, 1)
            row["status"] = "ok"
            per_user[rid] = pu
            fitted[rid] = m
        except Exception as e:
            row["status"] = f"FAILED: {e!r}"
            traceback.print_exc()
        row["runtime_s"] = round(time.time() - t0, 2)
        rows.append(row)
        print(f"{rid:10s} {row['status']:4s} warm MAP@12={row.get('warm_map12', float('nan')):.5f} "
              f"overall={row.get('overall_map12', float('nan')):.5f} cov={row.get('overall_coverage12', float('nan')):.4f} "
              f"t={row['runtime_s']}s")
        if mlflow:
            try:
                with mlflow.start_run(run_name=run_id):
                    mlflow.log_params({"exp": rid, "model": model_name, **{k: str(v) for k, v in params.items()},
                                       **split_info})
                    mlflow.log_metrics({k: v for k, v in row.items()
                                        if isinstance(v, (int, float)) and not isinstance(v, bool)})
                    mlflow.set_tag("status", row["status"])
            except Exception as e:
                print("MLflow logging failed for", rid, e)

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "experiment_results.csv", index=False)

    # ---- model selection: best ALS on the target segment (warm) by the primary metric ----
    als_ok = res[(res["model"] == "als") & (res["status"] == "ok") & ~res["exp"].str.contains("seed")]
    best_als = als_ok.sort_values("warm_map12", ascending=False).iloc[0]["exp"]
    best_pop = res[(res["model"] == "popularity") & (res["status"] == "ok")].sort_values("warm_map12").iloc[-1]["exp"]
    best_cf = res[(res["model"] == "item_cf") & (res["status"] == "ok")].sort_values("warm_map12").iloc[-1]["exp"]

    # ---- significance: paired bootstrap of AP differences (same customers) ----
    sig = {}
    for seg in ("overall", "warm", "cold"):
        for a, b in [(best_als, "B1"), (best_als, "B2"), (best_als, best_cf)]:
            pa, pb = per_user[a], per_user[b]
            mask = np.ones(len(pa), bool) if seg == "overall" else (pa["segment"] == seg).to_numpy()
            mean, lo, hi = paired_bootstrap(pa["ap"].to_numpy()[mask], pb["ap"].to_numpy()[mask])
            sig[f"{a}_minus_{b}_{seg}"] = {"diff_map12": mean, "ci95": [lo, hi], "significant": lo > 0 or hi < 0}
    seed_stats = {}
    for rid in ("A1", "A2"):
        s = res[res["exp"].str.match(rf"^{rid}(-seed\d)?$") & (res["status"] == "ok")]
        seed_stats[rid] = {"n_seeds": int(len(s)),
                           "warm_map12_mean": float(s["warm_map12"].mean()),
                           "warm_map12_std": float(s["warm_map12"].std()),
                           "overall_map12_mean": float(s["overall_map12"].mean()),
                           "overall_map12_std": float(s["overall_map12"].std()),
                           "warm_map12_values": s["warm_map12"].round(6).tolist()}
    summary = {"selected_als": best_als, "best_popularity": best_pop, "best_item_cf": best_cf,
               "selection_rule": "highest warm-customer MAP@12 among ALS configs (seed runs excluded)",
               "caveat": "configs are selected AND evaluated on the same validation week (no separate test week), "
                         "so the selected config's score is optimistic",
               "bootstrap_map12_differences": sig,
               "seed_robustness": seed_stats}
    (RESULTS / "experiment_summary.json").write_text(json.dumps(summary, indent=2))

    # ---- headline comparison table: spec baseline B1, best item-CF, selected ALS (+ B2) ----
    table = []
    for label, rid in [("Popularity (all train weeks)", "B1"), ("Popularity (last train week)", "B2"),
                       ("Item-item CF", best_cf), ("ALS", best_als)]:
        r = res.set_index("exp").loc[rid]
        for seg in ("overall", "warm", "cold"):
            table.append({"model": label, "exp": rid, "segment": seg, "n_customers": r[f"{seg}_n"],
                          "MAP@12": r[f"{seg}_map12"], "Recall@12": r[f"{seg}_recall12"],
                          "Coverage@12": r[f"{seg}_coverage12"], "Diversity@12": r[f"{seg}_diversity12"]})
    comp = pd.DataFrame(table)
    comp.to_csv(RESULTS / "model_comparison.csv", index=False)

    # ---- save the selected ALS model + metadata for the app ----
    fitted[best_als].save(MODELS / "als")
    meta = {"selected_model": "als", "exp": best_als, "params": fitted[best_als].params,
            "metrics": res.set_index("exp").loc[best_als].drop(["params"]).to_dict(),
            "data_split": split_info}
    (MODELS / "model_meta.json").write_text(json.dumps(meta, indent=2, default=str))

    from src.charts import make_charts
    make_charts(comp, res)
    print(comp.round(5).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
