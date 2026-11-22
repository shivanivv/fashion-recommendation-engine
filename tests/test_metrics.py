import numpy as np, pandas as pd
from src.evaluation import apk, recall_at_k, coverage_at_k, DiversityScorer

def test_apk_worked_example():
    # bought {A,B}; A at rank 1, B at rank 4 -> (1/2)*(1/1 + 2/4) = 0.75
    assert abs(apk({"A","B"}, ["A","x","y","B"]) - 0.75) < 1e-9
    # B at rank 12 -> (1/2)*(1 + 2/12)
    assert abs(apk({"A","B"}, ["A"]+[f"x{i}" for i in range(10)]+["B"]) - 0.5*(1+2/12)) < 1e-9

def test_apk_edge_cases():
    assert apk(set(), ["A"]) == 0.0
    assert apk({"A"}, ["x"]*12) == 0.0
    assert apk({"A"}, ["A"]) == 1.0
    # item outside top-12 does not count
    assert apk({"A"}, [f"x{i}" for i in range(12)]+["A"]) == 0.0
    # denominator capped at 12
    assert abs(apk(set(range(20)), list(range(12))) - 1.0) < 1e-9

def test_recall():
    assert recall_at_k({"A","B"}, ["A","x"]) == 0.5
    assert recall_at_k({"A","B"}, ["x"]) == 0.0

def test_coverage():
    assert coverage_at_k([[0,1],[1,2]], 10) == 0.3

def test_diversity():
    arts = pd.DataFrame({"article_id":[1,2,3],
        "product_type_name":["t","t","s"],"colour_group_name":["b","b","w"],
        "garment_group_name":["g","g","g"],"graphical_appearance_name":["p","p","p"],
        "section_name":["s","s","s"]})
    d = DiversityScorer(arts, np.array([1,2,3]))
    assert d.score([0,1]) == 0.0          # identical metadata
    assert abs(d.score([0,2]) - 0.4) < 1e-9  # 2 of 5 attributes differ
