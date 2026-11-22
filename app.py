"""H&M AI Personalization Studio - Streamlit demo.

Run:  streamlit run app.py
Env:  LLM_BACKEND=transformers|ollama|none  (default transformers, Qwen2.5-1.5B-Instruct on CPU)
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json

import numpy as np
import pandas as pd
import streamlit as st

from src.data_processing import COLD_START_THRESHOLD, ROOT, Data
from src.rag_assistant import WEAK_MATCH_THRESHOLD, Embedder, FashionAssistant, fmt_id, load_llm
from src.recommenders import ALSRecommender

st.set_page_config(page_title="H&M AI Personalization Studio", page_icon="🧥", layout="wide")

CSS = """
<style>
:root { --ink:#141414; --muted:#6b6b6b; --line:#e7e3dc; --paper:#faf8f5; --card:#ffffff; --accent:#b4232a; }
@media (prefers-color-scheme: dark) {
  :root { --ink:#f2efe9; --muted:#a9a59d; --line:#34322e; --paper:#161514; --card:#1f1e1c; --accent:#e0585e; }
}
.stApp { background: var(--paper); }
.block-container { padding-top: 1.6rem; max-width: 1400px; }
h1.title { font-family: 'Didot','Bodoni 72','Playfair Display',Georgia,serif; font-weight:600;
           letter-spacing:.02em; font-size:2.3rem; margin:0; color:var(--ink); }
p.subtitle { color:var(--muted); margin:.15rem 0 0 0; font-size:1rem; letter-spacing:.03em; }
.section { font-size:.78rem; letter-spacing:.18em; text-transform:uppercase; color:var(--muted);
           border-bottom:1px solid var(--line); padding-bottom:.35rem; margin:.4rem 0 .7rem 0; }
.card { background:var(--card); border:1px solid var(--line); border-radius:6px; padding:.65rem .75rem;
        min-height:122px; margin-bottom:.6rem; }
.card .rank { font-size:.7rem; color:var(--muted); letter-spacing:.12em; }
.card .name { font-family: Georgia,serif; font-size:1.02rem; color:var(--ink); margin:.1rem 0 .2rem 0;
              line-height:1.2; }
.card .meta { font-size:.8rem; color:var(--muted); line-height:1.35; }
.card .id { font-family: ui-monospace,Menlo,monospace; font-size:.72rem; color:var(--muted); }
.badge { display:inline-block; padding:.12rem .55rem; border-radius:999px; font-size:.75rem;
         border:1px solid var(--line); color:var(--ink); background:var(--card); margin-right:.3rem; }
.badge.warm { border-color:#2e7d4f; color:#2e7d4f; }
.badge.cold { border-color:var(--accent); color:var(--accent); }
.answer { background:var(--card); border-left:3px solid var(--ink); padding:.8rem 1rem; border-radius:4px;
          color:var(--ink); white-space:pre-wrap; font-size:.95rem; }
.note { font-size:.78rem; color:var(--muted); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------------------
# Cached resources (loaded once per server process)
# ---------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading data and the trained ALS model…")
def load_core():
    d = Data()
    rec = ALSRecommender.load(ROOT / "models" / "als", d.X)
    meta = json.loads((ROOT / "models" / "model_meta.json").read_text())
    return d, rec, meta


@st.cache_resource(show_spinner="Loading embedding model…")
def load_embedder():
    return Embedder()


@st.cache_resource(show_spinner="Loading the language model (first time only, ~30 s)…")
def load_llm_cached(backend: str):
    return load_llm(backend)


def demo_customers(d: Data, n_each: int = 25) -> pd.DataFrame:
    """Deterministic list of demo customers: warm and cold-start, all with validation purchases."""
    val_c = set(d.val["customer_id"])
    df = pd.DataFrame({"customer_id": d.customers, "n_tx": d.n_train_tx})
    df = df[df["customer_id"].isin(val_c)]
    rng = np.random.default_rng(42)
    warm = df[df["n_tx"] >= 5].sample(n_each, random_state=42)
    cold = df[(df["n_tx"] > 0) & (df["n_tx"] < COLD_START_THRESHOLD)].sample(n_each // 2, random_state=42)
    zero = df[df["n_tx"] == 0].sample(max(1, n_each // 5), random_state=42)
    out = pd.concat([warm, cold, zero]).sort_values("n_tx", ascending=False)
    out["label"] = [f"{c[:10]}…  ·  {k} purchases" for c, k in zip(out["customer_id"], out["n_tx"])]
    return out


def card(r) -> str:
    def esc(s):
        return str(s).replace("<", "&lt;").replace(">", "&gt;")
    colour = r.colour_group_name or "colour n/a"
    return (f"<div class='card'><div class='rank'>#{r.rank}</div>"
            f"<div class='name'>{esc(r.prod_name) or 'Unnamed product'}</div>"
            f"<div class='meta'>{esc(r.product_type_name)} · {esc(colour)}<br>{esc(r.index_name)}</div>"
            f"<div class='id'>{fmt_id(r.article_id)}</div></div>")


# ---------------------------------------------------------------------------------------
d, rec, meta = load_core()
embedder = load_embedder()

st.markdown("<h1 class='title'>H&amp;M AI Personalization Studio</h1>"
            "<p class='subtitle'>Discover your style through personalized AI recommendations.</p>",
            unsafe_allow_html=True)
st.caption("Student prototype built on the public Kaggle *H&M Personalized Fashion Recommendations* "
           "dataset (2018–2020). Not an official H&M product; no product images are shown.")

with st.sidebar:
    st.markdown("### Settings")
    backend = st.selectbox("Language model", ["transformers", "ollama", "none"],
                           index=["transformers", "ollama", "none"].index(os.environ.get("LLM_BACKEND", "transformers")),
                           help="transformers = local Qwen2.5-1.5B-Instruct on CPU. none = retrieval only.")
    pool = st.radio("Assistant searches", [12, 50], index=0,
                    format_func=lambda n: "my 12 recommendations" if n == 12 else "top-50 ALS candidates",
                    help="12 = only the products shown to you. 50 = a wider personalised pool "
                         "(better occasion matches, but may cite items not in the grid).")
    st.markdown("---")
    p = meta["params"]
    st.markdown(f"**Recommendation model:** implicit ALS  \n{p['factors']} factors · reg {p['regularization']} · "
                f"alpha {p['alpha']} · {p['weighting']} weights · seed {p['seed']}")
    m = meta["metrics"]
    st.markdown(f"Offline MAP@12 (val week 16–22 Sep 2020): **{m['overall_map12']:.4f}** overall, "
                f"{m['warm_map12']:.4f} warm customers.")
    st.caption("Offline metric, not an online A/B result.")

llm, llm_status = load_llm_cached(backend)
assistant = FashionAssistant(d, rec, embedder, llm, llm_status)

# ---- Section 1: customer -------------------------------------------------------------
left, right = st.columns([1.55, 1], gap="large")
with left:
    st.markdown("<div class='section'>1 · Customer</div>", unsafe_allow_html=True)
    demos = demo_customers(d)
    c1, c2 = st.columns([1.3, 1])
    with c1:
        typical = int(np.argmin(np.abs(demos["n_tx"].to_numpy() - 10)))  # default: a typical warm customer
        label = st.selectbox("Select a customer profile", demos["label"], index=typical)
    with c2:
        typed = st.text_input("…or paste any customer ID from the sample", "")
    cust = typed.strip() if typed.strip() else demos.set_index("label").loc[label, "customer_id"]
    if cust not in d.cust2idx:
        st.error("That customer ID is not in the 30,000-customer sample.")
        st.stop()
    u = d.cust2idx[cust]
    n_tx = int(d.n_train_tx[u])
    hist = d.train[d.train["customer_id"] == cust].merge(d.articles, on="article_id", how="left")
    seg = "warm" if n_tx >= COLD_START_THRESHOLD else "cold"
    seg_txt = ("Warm customer – personalised by ALS" if seg == "warm" else
               ("Cold-start – no history, shown best-sellers" if n_tx == 0 else
                "Cold-start – fewer than 3 purchases, personalisation is weak"))
    st.markdown(f"<span class='badge {seg}'>{seg_txt}</span>"
                f"<span class='badge'>{n_tx} training purchases</span>"
                f"<span class='badge'>{hist['article_id'].nunique()} distinct items</span>",
                unsafe_allow_html=True)
    if len(hist):
        top_types = hist["product_type_name"].value_counts().head(3)
        top_cols = hist["colour_group_name"].value_counts().head(3)
        last = hist.sort_values("t_dat", ascending=False).drop_duplicates("article_id").head(4)
        st.markdown(f"<p class='note'>Buys mostly: <b>{', '.join(top_types.index)}</b> · "
                    f"colours: {', '.join(top_cols.index)} · recent: "
                    + ", ".join(f"{r.prod_name} ({r.product_type_name})" for r in last.itertuples())
                    + "</p>", unsafe_allow_html=True)

    # ---- Section 2: recommendations ----------------------------------------------------
    heading = ("Your 12 personalised recommendations " if n_tx > 0
               else "12 best-sellers for you (no purchase history yet) ")
    st.markdown("<div class='section'>2 · " + heading +
                "<span style='text-transform:none;letter-spacing:0'>· model: implicit ALS"
                + (" (popularity fallback)" if n_tx == 0 else "") + "</span></div>", unsafe_allow_html=True)
    recs = assistant.recommendations(cust, n=12)
    for row_start in range(0, 12, 4):
        cols = st.columns(4)
        for col, r in zip(cols, recs.iloc[row_start:row_start + 4].itertuples()):
            col.markdown(card(r), unsafe_allow_html=True)

    # ---- Section 4: transparency --------------------------------------------------------
    with st.expander("4 · Why these products?", expanded=False):
        st.write(rec.explain() if n_tx > 0 else
                 "This customer has no purchases in the training period, so collaborative filtering has "
                 "nothing to learn from. They see the best-selling items instead (cold-start fallback).")
        if n_tx > 0:
            item_idx = [d.item2idx[a] for a in recs["article_id"]]
            because = rec.because_of(u, item_idx)
            arts = d.articles.set_index("article_id")
            rows = []
            for a, i in zip(recs["article_id"], item_idx):
                src = because.get(i)
                if src is not None:
                    sa = d.items[src]
                    src_name = f"{arts.loc[sa, 'prod_name']} ({arts.loc[sa, 'colour_group_name']}, {fmt_id(sa)})"
                else:
                    src_name = "–"
                rows.append({"Recommended": arts.loc[a, "prod_name"], "Article": fmt_id(a),
                             "Most influenced by your purchase of": src_name})
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("Already-purchased items are never recommended. Only purchase history is used – "
                   "no demographics, browsing or location data.")

# ---- Section 3: assistant ---------------------------------------------------------------
with right:
    st.markdown("<div class='section'>3 · AI styling assistant</div>", unsafe_allow_html=True)
    st.markdown(f"<p class='note'>LLM: {llm_status}</p>", unsafe_allow_html=True)
    examples = ["What could I wear to a winter wedding?", "Suggest a casual weekend outfit.",
                "What would work for a summer holiday?", "I need something suitable for a business meeting.",
                "Suggest a comfortable everyday look."]
    ex = st.selectbox("Example questions", ["(type your own)"] + examples)
    q = st.text_input("Ask a style question", value="" if ex == "(type your own)" else ex,
                      placeholder="e.g. What could I wear to a winter wedding?")
    if st.button("Ask", type="primary", use_container_width=True) and q.strip():
        with st.spinner("Retrieving matching products and writing a suggestion…"):
            res = assistant.ask(cust, q.strip(), recs=recs if pool == 12 else None, pool_size=pool)
        st.session_state["res"] = res
    res = st.session_state.get("res")
    if res is not None and res.customer_id == cust:
        weak = res.retrieved["similarity"].max() < WEAK_MATCH_THRESHOLD
        if weak:
            st.warning("None of the products is a close match for this question – the answer may be limited.")
        if res.answer:
            g = res.grounding
            st.markdown(f"<div class='answer'>{res.answer}</div>", unsafe_allow_html=True)
            if g.get("grounded"):
                st.success("Grounding check passed: only retrieved products were referenced.", icon="✅")
            else:
                issues = g.get("ungrounded_ids", []) + g.get("unsupported_terms", []) + g.get("misattributed_terms", [])
                st.error("Grounding check FAILED – the answer mentions details not supported by the "
                         f"retrieved products: {', '.join(issues) or 'no retrieved product cited'}", icon="⚠️")
            st.caption(f"Generated by {res.llm_status} in {res.latency_s:.1f}s.")
        else:
            st.info(f"No AI answer: {res.llm_status.rstrip('.')}. Below are the products that best match your question "
                    "(retrieval only – no text was generated).")
        st.markdown("**Evidence – products sent to the model**")
        ev = res.retrieved.assign(article=res.retrieved["article_id"].map(fmt_id))[
            ["article", "prod_name", "product_type_name", "colour_group_name", "similarity"]]
        ev.columns = ["Article", "Product", "Type", "Colour", "Similarity"]
        st.dataframe(ev.round(3), hide_index=True, use_container_width=True)
