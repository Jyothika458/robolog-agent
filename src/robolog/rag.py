"""Retrieval-augmented generation (RAG) over a small domain knowledge base.

Knowledge sources (``robolog/knowledge``):
* sensor dictionaries (C-MAPSS + robot)        -> kind = "schema"
* pandas / DuckDB idioms                       -> kind = "idiom"
* failure-mode signatures for robot joints     -> kind = "failure"
* question -> code exemplars                   -> kind = "example"
plus an auto-generated statistical profile of every loaded table (kind = "profile").

Dense retrieval uses sentence-transformers (all-MiniLM-L6-v2). If it is not installed or
cannot be downloaded, a TF-IDF retriever is used instead, so the pipeline always runs.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

KB_DIR = Path(__file__).parent / "knowledge"
KIND_BY_FILE = {"cmapss_dictionary.md": "schema", "robot_dictionary.md": "schema",
                "pandas_duckdb_idioms.md": "idiom", "failure_modes.md": "failure"}


@dataclass
class Doc:
    id: str
    text: str
    kind: str
    meta: dict | None = None


def load_markdown_docs(kb_dir: Path = KB_DIR) -> list[Doc]:
    docs = []
    for path in sorted(kb_dir.glob("*.md")):
        kind = KIND_BY_FILE.get(path.name, "schema")
        chunks = re.split(r"\n(?=# )", path.read_text())
        for i, ch in enumerate(chunks):
            ch = ch.strip()
            if ch:
                title = ch.splitlines()[0].lstrip("# ").strip()
                docs.append(Doc(f"{path.stem}#{i}", ch, kind, {"title": title}))
    return docs


def load_examples(kb_dir: Path = KB_DIR) -> list[Doc]:
    docs = []
    for i, line in enumerate((kb_dir / "examples.jsonl").read_text().splitlines()):
        if line.strip():
            d = json.loads(line)
            docs.append(Doc(f"example#{i}", d["question"], "example", d))
    return docs


def profile_table(name: str, df: pd.DataFrame, max_cols: int = 60) -> list[Doc]:
    """Compact per-table profile (dtype, range, cardinality) - grounding for column names."""
    lines = [f"# Table `{name}`: {len(df)} rows x {df.shape[1]} columns"]
    for c in list(df.columns)[:max_cols]:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            lines.append(f"- {c} ({s.dtype}): min={s.min():.4g}, max={s.max():.4g}, mean={s.mean():.4g}")
        elif pd.api.types.is_datetime64_any_dtype(s):
            lines.append(f"- {c} (datetime): {s.min()} .. {s.max()}")
        else:
            vals = s.astype(str).unique()[:8]
            lines.append(f"- {c} ({s.dtype}): {s.nunique()} distinct, e.g. {list(vals)}")
    return [Doc(f"profile#{name}", "\n".join(lines), "profile", {"table": name})]


def compact_schema(tables: dict[str, pd.DataFrame]) -> str:
    """Column names + dtypes only (what the no-RAG baseline sees)."""
    out = []
    for name, df in tables.items():
        cols = ", ".join(f"{c}:{str(t)}" for c, t in df.dtypes.items())
        out.append(f"Table `{name}` ({len(df)} rows): {cols}")
    return "\n".join(out)


class Retriever:
    def __init__(self, docs: list[Doc], model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 use_dense: bool = True):
        self.docs = docs
        self.backend = "tfidf"
        self._st = None
        if use_dense:
            try:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer(model_name)
                self.backend = "dense:" + model_name.split("/")[-1]
            except Exception as e:
                print(f"[rag] dense encoder unavailable ({type(e).__name__}); using TF-IDF")
        self._fit()

    def _fit(self):
        texts = [d.text for d in self.docs]
        if self._st is not None:
            self.mat = self._st.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                          token_pattern=r"(?u)\b\w+\b")
            m = self._tfidf.fit_transform(texts)
            self.mat = m

    def add(self, docs: list[Doc]):
        self.docs.extend(docs)
        self._fit()

    def _encode(self, q: str):
        if self._st is not None:
            return self._st.encode([q], normalize_embeddings=True, show_progress_bar=False)[0]
        return self._tfidf.transform([q])

    def search(self, query: str, k: int = 4, kinds: set[str] | None = None) -> list[tuple[Doc, float]]:
        qv = self._encode(query)
        if self._st is not None:
            scores = self.mat @ qv
        else:
            scores = (self.mat @ qv.T).toarray().ravel()
        order = np.argsort(-scores)
        out = []
        for i in order:
            d = self.docs[i]
            if kinds and d.kind not in kinds:
                continue
            out.append((d, float(scores[i])))
            if len(out) >= k:
                break
        return out


def build_retriever(tables: dict[str, pd.DataFrame] | None = None, use_dense: bool = True) -> Retriever:
    docs = load_markdown_docs() + load_examples()
    for name, df in (tables or {}).items():
        docs += profile_table(name, df)
    return Retriever(docs, use_dense=use_dense)
