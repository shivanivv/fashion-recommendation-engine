"""RAG fashion assistant built on top of the recommender.

Pipeline (per question):
 1. customer -> top-12 recommendations from the trained ALS model
 2. look up those products' metadata text
 3. embed product texts + question with all-MiniLM-L6-v2
 4. cosine similarity -> keep the top-k (default 4) products
 5. send ONLY those products to the LLM with strict grounding instructions
 6. automatic grounding check on the answer (article IDs, garment and colour words)

LLM backends (env var LLM_BACKEND):
  "transformers" (default) local Hugging Face model, LLM_MODEL (default Qwen/Qwen2.5-1.5B-Instruct)
  "ollama"       local Ollama server at OLLAMA_HOST (default http://localhost:11434), OLLAMA_MODEL
  "none"         no generation; the app shows retrieved products and says the LLM is unavailable
No API keys are needed or stored. A template answer is never presented as an LLM answer.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW_TOKENS = 160
# If the best product-question cosine similarity is below this, retrieval is flagged as a weak
# match (prompt tells the LLM, UI shows a warning). Heuristic, NOT tuned: in the few development
# examples, loosely on-topic top matches scored ~0.27-0.40 and an off-topic case (business meeting
# vs leggings/denim) scored ~0.08.
WEAK_MATCH_THRESHOLD = 0.15

SYSTEM_PROMPT = """You are a careful H&M styling assistant.
Rules:
- Use ONLY the products in the PRODUCTS list. Never mention any other garment, accessory or brand.
- Refer to each product you use by its article ID in square brackets and its name, e.g. [0706016001] Jade HW Skinny Denim.
- Only state colours, materials and details that are written in the product text. Do not guess fit, fabric, price or availability.
- If the products do not suit the question well, say so plainly in one sentence.

Answer format:
One sentence with the overall styling idea.
Then 2-3 bullet points, each: [article ID] product name - why it works for the question, using only the product text."""

# words that indicate a garment / colour; used to detect unsupported details in answers
GARMENT_WORDS = [
    "dress", "skirt", "blazer", "jacket", "coat", "suit", "shirt", "blouse", "t-shirt", "top", "sweater",
    "jumper", "cardigan", "hoodie", "trousers", "jeans", "jeggings", "joggers", "leggings", "shorts",
    "heels", "boots", "sneakers", "trainers", "sandals", "shoes", "loafers", "bag", "handbag", "clutch",
    "scarf", "hat", "belt", "tie", "necklace", "earrings", "jewellery", "jewelry", "socks", "tights",
    "bra", "swimsuit", "bikini", "vest", "tank", "polo", "chinos", "pumps", "gloves", "sunglasses",
]
COLOUR_WORDS = [
    "black", "white", "red", "blue", "navy", "green", "yellow", "pink", "purple", "orange", "brown",
    "beige", "grey", "gray", "gold", "silver", "khaki", "turquoise", "burgundy", "cream", "lilac",
]
ID_RE = re.compile(r"\b0?(\d{9})\b")


def fmt_id(article_id) -> str:
    return str(int(article_id)).zfill(10)


# --------------------------------------------------------------------------------------
# LLM backends
# --------------------------------------------------------------------------------------
class LLMUnavailable(RuntimeError):
    pass


class TransformersLLM:
    name = "transformers"

    def __init__(self, model_name: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_name = model_name or os.environ.get("LLM_MODEL", DEFAULT_LLM)
        torch.manual_seed(0)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=torch.float32).eval()

    def generate(self, system: str, user: str, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      repetition_penalty=1.05)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class OllamaLLM:
    name = "ollama"

    def __init__(self, model_name: str | None = None):
        import requests
        self.requests = requests
        self.host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.model_name = model_name or os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b")
        try:
            tags = requests.get(f"{self.host}/api/tags", timeout=3).json()
        except Exception as e:
            raise LLMUnavailable(f"Ollama server not reachable at {self.host}: {e}")
        if not any(m.get("name", "").startswith(self.model_name) for m in tags.get("models", [])):
            raise LLMUnavailable(f"Ollama model '{self.model_name}' not pulled (run: ollama pull {self.model_name})")

    def generate(self, system, user, max_new_tokens=MAX_NEW_TOKENS):
        r = self.requests.post(f"{self.host}/api/chat", timeout=300, json={
            "model": self.model_name, "stream": False,
            "options": {"temperature": 0, "num_predict": max_new_tokens},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


def load_llm(backend: str | None = None):
    """Return (llm or None, status message). Never raises: the app degrades gracefully."""
    backend = (backend or os.environ.get("LLM_BACKEND", "transformers")).lower()
    if backend == "none":
        return None, "LLM disabled (LLM_BACKEND=none)."
    try:
        llm = OllamaLLM() if backend == "ollama" else TransformersLLM()
        return llm, f"{llm.name}: {llm.model_name}"
    except Exception as e:
        return None, f"LLM unavailable ({backend}): {e}"


# --------------------------------------------------------------------------------------
# Retrieval + grounding
# --------------------------------------------------------------------------------------
class Embedder:
    def __init__(self, model_name: str = EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu")
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in texts if t not in self._cache]
        if missing:
            vecs = self.model.encode(missing, normalize_embeddings=True, convert_to_numpy=True)
            self._cache.update(zip(missing, vecs))
        return np.stack([self._cache[t] for t in texts])


@dataclass
class RagResult:
    question: str
    customer_id: str
    recommended: pd.DataFrame
    retrieved: pd.DataFrame          # top-k products with 'similarity'
    answer: str | None
    llm_status: str
    latency_s: float
    grounding: dict = field(default_factory=dict)


def check_grounding(answer: str, retrieved: pd.DataFrame, recommended: pd.DataFrame) -> dict:
    """Automatic grounding check.
    - cited_ids: article IDs mentioned in the answer
    - ungrounded_ids: cited IDs NOT in the retrieved set (includes invented IDs)
    - unsupported_terms: garment/colour words in the answer that occur in none of the retrieved
      product texts, e.g. suggesting a 'skirt' when no skirt was retrieved
    - grounded: no ungrounded IDs, at least one retrieved product cited, no unsupported terms
    """
    if not answer:
        return {}
    retrieved_ids = {fmt_id(a) for a in retrieved["article_id"]}
    cited = {fmt_id(m) for m in ID_RE.findall(answer)}
    ungrounded = sorted(cited - retrieved_ids)
    context = " ".join(retrieved["text"]).lower()
    ans = answer.lower()
    unsupported = []
    for w in GARMENT_WORDS + COLOUR_WORDS:
        if re.search(rf"\b{re.escape(w)}s?\b", ans) and not re.search(rf"\b{re.escape(w)}", context):
            unsupported.append(w)
    misattributed = _misattributed_terms(answer, retrieved)
    names_mentioned = [n for n in retrieved["prod_name"] if n and n.lower() in ans]
    says_insufficient = bool(re.search(r"(not (well )?suit|don't|do not|isn't|is not|no .*(suitable|appropriate)|"
                                       r"limited|not enough|lack|unfortunately|none of)", ans))
    return {
        "cited_ids": sorted(cited), "retrieved_ids_cited": sorted(cited & retrieved_ids),
        "ungrounded_ids": ungrounded, "unsupported_terms": unsupported,
        "misattributed_terms": misattributed,
        "names_mentioned": names_mentioned, "acknowledges_limits": says_insufficient,
        "grounded": ((not ungrounded) and bool(cited & retrieved_ids or names_mentioned)
                     and not unsupported and not misattributed),
    }


def _words_in(segment: str) -> list[str]:
    return [w for w in GARMENT_WORDS + COLOUR_WORDS if re.search(rf"\b{re.escape(w)}s?\b", segment)]


def _misattributed_terms(answer: str, retrieved: pd.DataFrame) -> list[str]:
    """Per-product check: a garment/colour word attached to a specific product must appear in
    THAT product's text. Two heuristics (a lower bound; manual rubric scoring complements it):
      a) the words right after an article ID, up to the next punctuation or ID ("[id] Liza Shorts")
      b) a sentence that mentions exactly one retrieved product (by ID or by name)."""
    texts = {fmt_id(r.article_id): r.text.lower() for r in retrieved.itertuples()}
    names = {fmt_id(r.article_id): r.prod_name.lower() for r in retrieved.itertuples() if r.prod_name}
    ans = answer.lower()
    flags = set()
    for m in re.finditer(r"\[?0?(\d{9})\]?([^\[\].,;:\n\-–]*)", ans):
        aid = m.group(1).zfill(10)
        if aid in texts:
            for w in _words_in(m.group(2)):
                if not re.search(rf"\b{re.escape(w)}", texts[aid]):
                    flags.add(f"{w} -> {aid}")
    for sent in re.split(r"(?<=[.!?])\s+|\n+", ans):
        hits = {aid for aid in texts if aid in sent or aid.lstrip("0") in sent
                or (aid in names and re.search(rf"\b{re.escape(names[aid])}\b", sent))}
        if len(hits) == 1:
            aid = hits.pop()
            for w in _words_in(sent):
                if w in COLOUR_WORDS and not re.search(rf"\b{re.escape(w)}", texts[aid]):
                    flags.add(f"{w} -> {aid}")
    return sorted(flags)


class FashionAssistant:
    """Ties the trained recommender, the embedder and the LLM together."""

    def __init__(self, data, recommender, embedder: Embedder | None = None, llm=None,
                 llm_status: str = "", top_k: int = 4):
        self.d = data
        self.rec = recommender
        self.embedder = embedder or Embedder()
        self.llm = llm
        self.llm_status = llm_status or ("ready" if llm else "LLM not configured")
        self.top_k = top_k
        self.articles = data.articles.set_index("article_id")

    def recommendations(self, customer_id: str, n: int = 12) -> pd.DataFrame:
        u = self.d.cust2idx[customer_id]
        idx = self.rec.recommend([u], N=n)[0]
        art_ids = self.d.items[idx]
        df = self.articles.reindex(art_ids).reset_index()
        df["rank"] = np.arange(1, len(df) + 1)
        df["text"] = df["text"].fillna("").replace("", "No description available.")
        return df

    def retrieve(self, question: str, recs: pd.DataFrame) -> pd.DataFrame:
        q = self.embedder.encode([question])[0]
        P = self.embedder.encode(recs["text"].tolist())
        sims = P @ q                                  # cosine similarity (vectors are normalised)
        out = recs.assign(similarity=sims).sort_values("similarity", ascending=False)
        return out.head(self.top_k).reset_index(drop=True)

    @staticmethod
    def build_prompt(question: str, retrieved: pd.DataFrame) -> str:
        lines = [f"[{fmt_id(r.article_id)}] {r.text}" for r in retrieved.itertuples()]
        note = ""
        if retrieved["similarity"].max() < WEAK_MATCH_THRESHOLD:
            note = ("\nNOTE: none of these products is a close match for the question. "
                    "Say so first, then suggest at most one product only if it is reasonable.")
        return "PRODUCTS:\n" + "\n".join(lines) + note + f"\n\nQUESTION: {question}"

    def ask(self, customer_id: str, question: str, recs: pd.DataFrame | None = None,
            pool_size: int = 12) -> RagResult:
        """pool_size = how many ALS recommendations retrieval searches over (12 = what the
        customer sees; larger pools trade 'only what you see' for better occasion matches)."""
        t0 = time.time()
        recs = recs if recs is not None else self.recommendations(customer_id, n=pool_size)
        retrieved = self.retrieve(question, recs)
        answer = None
        if self.llm is not None:
            answer = self.llm.generate(SYSTEM_PROMPT, self.build_prompt(question, retrieved))
        res = RagResult(question, customer_id, recs, retrieved, answer, self.llm_status,
                        round(time.time() - t0, 2))
        res.grounding = check_grounding(answer, retrieved, recs) if answer else {}
        return res


def build_default_assistant(llm_backend: str | None = None):
    """Load processed data + saved ALS model + embedder + LLM (used by app and evaluation)."""
    from src.data_processing import ROOT, Data
    from src.recommenders import ALSRecommender
    d = Data()
    rec = ALSRecommender.load(ROOT / "models" / "als", d.X)
    llm, status = load_llm(llm_backend)
    return FashionAssistant(d, rec, Embedder(), llm, status)


if __name__ == "__main__":
    import sys
    a = build_default_assistant()
    cust = a.d.customers[int(np.argmax(a.d.n_train_tx))] if len(sys.argv) < 2 else sys.argv[1]
    r = a.ask(cust, "What could I wear to a winter wedding?")
    print(a.llm_status)
    print(r.retrieved[["article_id", "prod_name", "similarity"]])
    print(r.answer)
    print(json.dumps(r.grounding, indent=2), r.latency_s, "s")
