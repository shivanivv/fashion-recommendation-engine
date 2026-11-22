import json, numpy as np
from src.data_processing import Data, ROOT
from src.recommenders import ALSRecommender

def test_saved_als_reloads_and_matches():
    d = Data()
    meta = json.loads((ROOT / "models/model_meta.json").read_text())
    loaded = ALSRecommender.load(ROOT / "models/als", d.X)
    fresh = ALSRecommender(**meta["params"]).fit(d.X)
    users = np.arange(0, 3000, 7)
    a, b = loaded.recommend(users), fresh.recommend(users)
    assert all(np.array_equal(x, y) for x, y in zip(a, b)), "retraining with same seed must reproduce saved model"
    for u, r in zip(users, a):
        seen = set(d.X.indices[d.X.indptr[u]:d.X.indptr[u+1]])
        assert len(r) == 12 and len(set(r)) == 12 and not (seen & set(r.tolist()))

def test_no_temporal_leakage():
    d = Data()
    assert d.train.t_dat.max() < d.val.t_dat.min()
    assert d.X.sum() == len(d.train)   # matrix built from training rows only

def test_because_of_returns_a_past_purchase():
    d = Data()
    m = ALSRecommender.load(ROOT / "models/als", d.X)
    u = int(np.argmax(d.n_train_tx))
    recs = m.recommend([u])[0]
    seen = set(d.X.indices[d.X.indptr[u]:d.X.indptr[u+1]].tolist())
    because = m.because_of(u, recs)
    assert set(because) == set(recs.tolist())
    assert all(v in seen for v in because.values()), "explanation must point to one of the customer's purchases"
    zero = int(np.where(d.n_train_tx == 0)[0][0])
    assert all(v is None for v in m.because_of(zero, recs).values())
