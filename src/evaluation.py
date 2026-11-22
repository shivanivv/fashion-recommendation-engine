"""Offline evaluation: MAP@12, Recall@12, catalogue coverage@12, intra-list diversity@12.

Ground truth = articles each customer bought in the validation week (16-22 Sep 2020).
Only customers with at least one validation purchase are scored, and every model is scored
on exactly the same customers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K = 12
DIVERSITY_ATTRS = ["product_type_name", "colour_group_name", "garment_group_name",
                   "graphical_appearance_name", "section_name"]


def apk(actual: set, predicted, k: int = K) -> float:
    """Average precision at k (Kaggle H&M definition).
    AP@k = 1/min(|actual|, k) * sum_{i<=k} P(i) * rel(i)."""
    if not actual:
        return 0.0
    hits, score = 0, 0.0
    for i, p in enumerate(list(predicted)[:k]):
        if p in actual and p not in list(predicted)[:i]:
            hits += 1
            score += hits / (i + 1.0)
    return score / min(len(actual), k)


def recall_at_k(actual: set, predicted, k: int = K) -> float:
    if not actual:
        return 0.0
    return len(actual & set(list(predicted)[:k])) / len(actual)


def coverage_at_k(rec_lists, catalogue_size: int, k: int = K) -> float:
    """Share of the training catalogue that appears in at least one customer's top-k."""
    seen = set()
    for r in rec_lists:
        seen.update(list(r)[:k])
    return len(seen) / catalogue_size


class DiversityScorer:
    """Intra-list diversity = mean pairwise dissimilarity of the k items in a list.
    dissimilarity(i, j) = fraction of DIVERSITY_ATTRS on which i and j differ (0..1)."""

    def __init__(self, articles: pd.DataFrame, items: np.ndarray):
        a = articles.set_index("article_id").reindex(items)
        self.codes = np.stack([pd.factorize(a[c].fillna("NA"))[0] for c in DIVERSITY_ATTRS], axis=1)

    def score(self, item_idx_list) -> float:
        idx = np.asarray(list(item_idx_list))
        if len(idx) < 2:
            return np.nan
        c = self.codes[idx]                               # (n, attrs)
        diff = (c[:, None, :] != c[None, :, :]).mean(axis=2)
        n = len(idx)
        return float(diff[np.triu_indices(n, 1)].mean())


def evaluate(model, data, k: int = K, diversity: DiversityScorer | None = None) -> pd.DataFrame:
    """Return one row per evaluated customer with ap, recall, diversity and segment."""
    truth = data.val_truth()                              # uidx -> set(article_id)
    uidxs = np.array(sorted(truth))
    recs = model.recommend(uidxs, N=k)
    diversity = diversity or DiversityScorer(data.articles, data.items)
    rows = []
    for u, r in zip(uidxs, recs):
        pred_articles = data.items[r]
        actual = truth[u]
        n_tx = int(data.n_train_tx[u])
        rows.append({
            "uidx": u, "n_train_tx": n_tx,
            "segment": "warm" if n_tx >= 3 else "cold",
            "zero_history": n_tx == 0,
            "ap": apk(actual, pred_articles, k),
            "recall": recall_at_k(actual, pred_articles, k),
            "diversity": diversity.score(r),
            "n_recs": len(r),
        })
    df = pd.DataFrame(rows)
    df.attrs["rec_lists"] = recs
    df.attrs["uidxs"] = uidxs
    return df


def summarise(per_user: pd.DataFrame, catalogue_size: int, k: int = K) -> dict:
    """Aggregate overall / warm / cold metrics. Coverage is computed per segment as well."""
    recs = per_user.attrs["rec_lists"]
    out = {}
    for seg, mask in {"overall": np.ones(len(per_user), bool),
                      "warm": (per_user["segment"] == "warm").to_numpy(),
                      "cold": (per_user["segment"] == "cold").to_numpy()}.items():
        sub = per_user[mask]
        out[f"{seg}_n"] = int(mask.sum())
        out[f"{seg}_map12"] = float(sub["ap"].mean())
        out[f"{seg}_recall12"] = float(sub["recall"].mean())
        out[f"{seg}_diversity12"] = float(sub["diversity"].mean())
        out[f"{seg}_coverage12"] = coverage_at_k([r for r, m in zip(recs, mask) if m], catalogue_size, k)
    return out
