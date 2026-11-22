"""Three recommenders with a common interface.

    model.fit(X)                         X = customer x item CSR purchase-count matrix (training only)
    model.recommend(uidxs, N=12) -> list[np.ndarray of item indices], one list per customer

Shared rules (so the comparison is fair):
* Items the customer already bought in training are never recommended.
* A customer with NO training history gets the popularity list (every model; it is the only
  sensible fallback, and it means the zero-history cold-start segment is identical across models).
* If a model produces fewer than N items (e.g. item-CF for a customer whose items have few
  neighbours) the list is topped up with popular items. The share of filled slots is reported.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # recommended by `implicit`

import pickle
from pathlib import Path

import numpy as np
import scipy.sparse as sp


def _top_unseen(scores: np.ndarray, seen: np.ndarray, n: int) -> np.ndarray:
    scores = scores.astype(np.float64, copy=True)
    scores[seen] = -np.inf
    k = min(n, int(np.isfinite(scores).sum()))
    if k == 0:
        return np.empty(0, dtype=np.int64)
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return idx[scores[idx] > 0]  # zero score = no evidence; leave slot for the popular fill


class Recommender:
    name = "base"

    def fit(self, X: sp.csr_matrix):
        self.X = X.tocsr()
        counts = np.asarray(self.X.sum(axis=0)).ravel()
        self.pop_order = np.argsort(-counts, kind="stable")  # fallback list
        self.filled_slots = 0
        self.total_slots = 0
        return self

    def _popular_fill(self, recs: np.ndarray, seen: np.ndarray, n: int) -> np.ndarray:
        if len(recs) >= n:
            return recs[:n]
        exclude = set(seen.tolist()) | set(recs.tolist())
        extra = []
        for i in self.pop_order:
            if i not in exclude:
                extra.append(i)
                if len(recs) + len(extra) == n:
                    break
        self.filled_slots += len(extra)
        return np.concatenate([recs, np.asarray(extra, dtype=np.int64)])

    def _recommend_one(self, u: int, seen: np.ndarray, n: int) -> np.ndarray:
        raise NotImplementedError

    def recommend(self, uidxs, N: int = 12) -> list[np.ndarray]:
        out = []
        for u in uidxs:
            seen = self.X.indices[self.X.indptr[u]:self.X.indptr[u + 1]]
            if len(seen) == 0:  # zero-history fallback is by design, not counted as a "fill"
                before = self.filled_slots
                recs = self._popular_fill(np.empty(0, dtype=np.int64), seen, N)
                self.filled_slots = before
            else:
                recs = self._popular_fill(self._recommend_one(u, seen, N), seen, N)
            self.total_slots += N
            out.append(recs)
        return out

    def explain(self) -> str:
        return ""


# ---------------------------------------------------------------------------------------
class PopularityRecommender(Recommender):
    """Most frequently purchased items in the training period, minus the customer's own."""
    name = "popularity"

    def __init__(self, item_counts: np.ndarray | None = None):
        """item_counts: optional custom popularity (e.g. only the last week of training)."""
        self.item_counts = item_counts

    def fit(self, X):
        super().fit(X)
        if self.item_counts is not None:
            self.pop_order = np.argsort(-self.item_counts, kind="stable")
        return self

    def _recommend_one(self, u, seen, n):
        return np.empty(0, dtype=np.int64)  # _popular_fill does the work

    def recommend(self, uidxs, N=12):
        out = super().recommend(uidxs, N)
        self.filled_slots = 0  # for popularity every slot is "popular" by definition
        return out

    def explain(self):
        return "Best-selling items in the training period that you have not bought yet."


# ---------------------------------------------------------------------------------------
class ItemCFRecommender(Recommender):
    """Item-item collaborative filtering with cosine similarity.

    sim(i, j) = |customers who bought i and j| / sqrt(|bought i| * |bought j|) on the binarised
    matrix. Only the top `k` neighbours of each item are kept (memory + noise reduction).
    score(u, j) = sum over items i the customer bought of sim(i, j).
    """
    name = "item_cf"

    def __init__(self, k_neighbours: int = 100, shrink: float = 0.0):
        """shrink > 0 applies sim = co / (sqrt(n_i * n_j) + shrink), which down-weights
        similarities supported by only one or two shared customers."""
        self.k = k_neighbours
        self.shrink = shrink

    def fit(self, X):
        super().fit(X)
        B = (self.X > 0).astype(np.float32).tocsc()
        co = (B.T @ B).tocsr()                      # co-purchase counts
        n = np.asarray(B.sum(axis=0)).ravel()
        co.setdiag(0)
        co.eliminate_zeros()
        coo = co.tocoo()
        denom = np.sqrt(n[coo.row] * n[coo.col]) + self.shrink   # cosine (+ optional shrinkage)
        S = sp.csr_matrix((coo.data / denom, (coo.row, coo.col)), shape=co.shape)
        self.S = self._prune(S, self.k)
        return self

    @staticmethod
    def _prune(S: sp.csr_matrix, k: int) -> sp.csr_matrix:
        rows, cols, vals = [], [], []
        for i in range(S.shape[0]):
            s, e = S.indptr[i], S.indptr[i + 1]
            if e == s:
                continue
            d, c = S.data[s:e], S.indices[s:e]
            if len(d) > k:
                top = np.argpartition(-d, k - 1)[:k]
                d, c = d[top], c[top]
            rows.append(np.full(len(c), i)); cols.append(c); vals.append(d)
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=S.shape)

    def _recommend_one(self, u, seen, n):
        scores = np.asarray(self.S[seen].sum(axis=0)).ravel()
        return _top_unseen(scores, seen, n)

    def explain(self):
        return "Items that other customers frequently bought together with items you bought."


# ---------------------------------------------------------------------------------------
class ALSRecommender(Recommender):
    """Implicit-feedback ALS (Hu, Koren & Volinsky 2008) via the `implicit` library.

    Purchases are implicit feedback: a purchase says 'probably likes', a non-purchase says
    nothing certain. ALS therefore models preference p_ui = 1 if bought else 0, weighted by
    confidence c_ui = 1 + alpha * w(r_ui), where r_ui = purchase count and w() is the
    repeat-purchase weighting: 'count' (r), 'log' (log1p r) or 'binary' (1 if r>0).
    """
    name = "als"

    def __init__(self, factors=32, regularization=0.01, alpha=10.0, iterations=15,
                 weighting="count", seed=42):
        self.params = dict(factors=factors, regularization=regularization, alpha=alpha,
                           iterations=iterations, weighting=weighting, seed=seed)

    def _weight(self, X):
        W = X.copy().astype(np.float32)
        if self.params["weighting"] == "binary":
            W.data[:] = 1.0
        elif self.params["weighting"] == "log":
            W.data = np.log1p(W.data)
        return W

    def fit(self, X):
        from implicit.als import AlternatingLeastSquares
        super().fit(X)
        p = self.params
        self.model = AlternatingLeastSquares(
            factors=p["factors"], regularization=p["regularization"], alpha=p["alpha"],
            iterations=p["iterations"], random_state=p["seed"], use_gpu=False)
        self.W = self._weight(self.X).tocsr()
        self.model.fit(self.W, show_progress=False)
        return self

    def recommend(self, uidxs, N=12):
        uidxs = np.asarray(list(uidxs))
        has_hist = np.diff(self.X.indptr)[uidxs] > 0
        model_recs = {}
        hist_users = uidxs[has_hist]
        if len(hist_users):
            ids, scores = self.model.recommend(hist_users, self.W[hist_users], N=N,
                                               filter_already_liked_items=True)
            for u, row, sc in zip(hist_users, ids, scores):
                valid = (row >= 0) & np.isfinite(sc)
                model_recs[u] = row[valid].astype(np.int64)
        out = []
        for u in uidxs:
            seen = self.X.indices[self.X.indptr[u]:self.X.indptr[u + 1]]
            recs = model_recs.get(u, np.empty(0, dtype=np.int64))
            before = self.filled_slots
            recs = self._popular_fill(recs, seen, N)
            if len(seen) == 0:
                self.filled_slots = before
            self.total_slots += N
            out.append(recs)
        return out

    def explain(self):
        return ("A matrix-factorisation model learned a 'taste vector' from your purchases and "
                "picked items whose vectors best match it.")

    def because_of(self, u: int, item_idxs) -> dict[int, int | None]:
        """For each recommended item, the past purchase that contributed most to its ALS score
        (uses implicit's built-in explain(); None for customers without history)."""
        if self.X.indptr[u + 1] == self.X.indptr[u]:
            return {int(i): None for i in item_idxs}
        out, weights = {}, None
        for i in item_idxs:
            # explain() indexes `user_items` by userid, so pass the single row with userid=0
            _, contrib, weights = self.model.explain(0, self.W[u], int(i), user_weights=weights, N=1)
            out[int(i)] = int(contrib[0][0]) if contrib else None
        return out

    # persistence -------------------------------------------------------------------------
    def save(self, path: Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path / "als_model.npz"))
        with open(path / "als_wrapper.pkl", "wb") as f:
            pickle.dump({"params": self.params}, f)

    @classmethod
    def load(cls, path: Path, X: sp.csr_matrix):
        from implicit.cpu.als import AlternatingLeastSquares
        path = Path(path)
        with open(path / "als_wrapper.pkl", "rb") as f:
            meta = pickle.load(f)
        obj = cls(**meta["params"])
        Recommender.fit(obj, X)
        obj.W = obj._weight(obj.X).tocsr()
        obj.model = AlternatingLeastSquares.load(str(path / "als_model.npz"))
        return obj
