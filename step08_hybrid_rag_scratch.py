"""Bước 8: Hybrid RAG từ con số 0 (Chunker + BM25 Inverted Index + Dense Vector + RRF + Reranker).

Triết lý "No Black-Box":
  1. Tự viết Markdown Section Chunker giữ nguyên cấu trúc bảng biểu & tiêu đề.
  2. Tự viết BM25 bằng cấu trúc dữ liệu Inverted Index (Hash Map) + công thức IDF chuẩn.
  3. Tự viết Dense Vector Search (LSA/SVD Embedding + L2 Norm + Cosine Similarity ma trận).
  4. Tự viết Reciprocal Rank Fusion (RRF) kết hợp BM25 + Dense + Reranker tăng điểm khớp mã lỗi.
  5. Chạy Benchmark định lượng Recall@3 & MRR trên 10 câu hỏi thực tế!
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import re

import numpy as np


def tokenize(text: str) -> list[str]:
    """Giữ nguyên mã lỗi có dấu gạch ngang như ERR-402-AUTH, INV-DUP-09, SLA-ENT-99."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


@dataclass
class Chunk:
    chunk_id: str
    doc_name: str
    heading: str
    text: str


@dataclass
class SearchHit:
    chunk: Chunk
    bm25_score: float
    dense_score: float
    rrf_score: float
    final_score: float


def load_and_chunk_kb(kb_dir: Path = Path("data/knowledge_base")) -> list[Chunk]:
    """Tách tài liệu Markdown theo đề mục (##) để không cắt đứt bảng biểu và quy tắc."""
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        sections = re.split(r"\n(?=## )", raw)
        for idx, sec in enumerate(sections, start=1):
            sec = sec.strip()
            if not sec:
                continue
            first_line = sec.splitlines()[0].lstrip("# ").strip()
            chunks.append(
                Chunk(
                    chunk_id=f"{path.name}#{idx}",
                    doc_name=path.name,
                    heading=first_line,
                    text=sec,
                )
            )
    return chunks


class BM25Index:
    """Sparse Search BM25 tự viết bằng Inverted Index (DSA: Hash Map + Posting List)."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.n_docs = len(chunks)
        self.doc_lens: list[int] = []
        self.inverted_index: dict[str, dict[int, int]] = defaultdict(dict)

        for doc_idx, ch in enumerate(chunks):
            toks = tokenize(ch.text)
            self.doc_lens.append(len(toks))
            for tok, freq in Counter(toks).items():
                self.inverted_index[tok][doc_idx] = freq

        self.avg_dl = sum(self.doc_lens) / max(self.n_docs, 1)

    def _idf(self, term: str) -> float:
        df = len(self.inverted_index.get(term, {}))
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def score_all(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float64)
        for term in tokenize(query):
            postings = self.inverted_index.get(term)
            if not postings:
                continue
            idf = self._idf(term)
            for doc_idx, tf in postings.items():
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


class DenseVectorIndex:
    """Dense Vector Search tự viết bằng TF-IDF + SVD (Latent Semantic Embedding) + Cosine Similarity."""

    def __init__(self, chunks: list[Chunk], dim: int = 24) -> None:
        self.chunks = chunks
        tokenized_docs = [tokenize(c.text) for c in chunks]

        # Xây từ điển & ma trận TF-IDF
        vocab = sorted({t for doc in tokenized_docs for t in doc})
        self.vocab_idx = {t: i for i, t in enumerate(vocab)}
        n_docs, n_vocab = len(chunks), len(vocab)

        df = np.zeros(n_vocab, dtype=np.float64)
        tf_mat = np.zeros((n_docs, n_vocab), dtype=np.float64)
        for i, doc in enumerate(tokenized_docs):
            counts = Counter(doc)
            for tok, cnt in counts.items():
                j = self.vocab_idx[tok]
                tf_mat[i, j] = 1.0 + math.log(cnt)
                df[j] += 1.0

        self.idf = np.log((n_docs + 1.0) / (df + 1.0)) + 1.0
        tfidf = tf_mat * self.idf

        # Nén xuống không gian vector ngữ nghĩa dày đặc bằng SVD (dùng lại toán Bước 5!)
        k = min(dim, n_docs - 1, n_vocab - 1)
        _, _, vt = np.linalg.svd(tfidf, full_matrices=False)
        self.projection = vt[:k].T  # (n_vocab, k)

        doc_vecs = tfidf @ self.projection
        norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
        self.doc_embeddings = doc_vecs / np.maximum(norms, 1e-12)

    def embed_query(self, query: str) -> np.ndarray:
        vec = np.zeros(len(self.vocab_idx), dtype=np.float64)
        for tok, cnt in Counter(tokenize(query)).items():
            if tok in self.vocab_idx:
                j = self.vocab_idx[tok]
                vec[j] = (1.0 + math.log(cnt)) * self.idf[j]
        dense = vec @ self.projection
        return dense / max(float(np.linalg.norm(dense)), 1e-12)

    def score_all(self, query: str) -> np.ndarray:
        q_emb = self.embed_query(query)
        return self.doc_embeddings @ q_emb  # Cosine similarity vì cả 2 đã L2-normalize!


class HybridRAGEngine:
    """Kết hợp BM25 + Dense Vector bằng Reciprocal Rank Fusion (RRF) + Reranker cục bộ."""

    def __init__(self, kb_dir: Path = Path("data/knowledge_base")) -> None:
        self.chunks = load_and_chunk_kb(kb_dir)
        self.bm25 = BM25Index(self.chunks)
        self.dense = DenseVectorIndex(self.chunks, dim=20)

    def search(self, query: str, top_k: int = 3, mode: str = "hybrid") -> list[SearchHit]:
        bm25_scores = self.bm25.score_all(query)
        dense_scores = self.dense.score_all(query)

        # Tính thứ hạng (rank 1..N) cho mỗi hệ thống để hợp nhất bằng RRF
        bm25_ranks = np.argsort(np.argsort(-bm25_scores)) + 1
        dense_ranks = np.argsort(np.argsort(-dense_scores)) + 1
        rrf_scores = (1.0 / (60.0 + bm25_ranks)) + (1.0 / (60.0 + dense_ranks))

        # Reranker nhẹ: thưởng thêm nếu khớp chính xác mã lỗi viết hoa (VD: ERR-402-AUTH, SLA-ENT-99)
        code_tokens = set(re.findall(r"\b[A-Z]{2,5}-[A-Z0-9]{2,5}(?:-[A-Z0-9]{2,6})?\b", query))
        rerank_boost = np.zeros(len(self.chunks), dtype=np.float64)
        if code_tokens:
            for i, ch in enumerate(self.chunks):
                if any(code in ch.text for code in code_tokens):
                    rerank_boost[i] = 0.05

        if mode == "bm25":
            final_scores = bm25_scores
        elif mode == "dense":
            final_scores = dense_scores
        else:
            final_scores = rrf_scores + rerank_boost

        top_indices = np.argsort(-final_scores)[:top_k]
        return [
            SearchHit(
                chunk=self.chunks[int(i)],
                bm25_score=round(float(bm25_scores[i]), 4),
                dense_score=round(float(dense_scores[i]), 4),
                rrf_score=round(float(rrf_scores[i]), 5),
                final_score=round(float(final_scores[i]), 5),
            )
            for i in top_indices
        ]


GOLDEN_RAG_BENCHMARK: list[tuple[str, str]] = [
    ("What should we do for duplicate charge INV-DUP-09?", "01_refund_policy.md"),
    ("How is a partial prorated refund calculated for Pro plans?", "01_refund_policy.md"),
    ("What service credit applies under SLA-ENT-99 when uptime is 98.4%?", "02_sla_and_escalation.md"),
    ("When is human escalation to TAM mandatory?", "02_sla_and_escalation.md"),
    ("How to resolve card declined error ERR-402-AUTH?", "03_billing_and_payment_errors.md"),
    ("What is the API rate limit for ERR-429-RATE on Enterprise?", "04_technical_troubleshooting.md"),
    ("Can support disable MFA via email request for locked users?", "05_account_security_and_access.md"),
    ("What is the remedy if hardware kit shipping is delayed 8 business days?", "06_shipping_and_fulfillment.md"),
    ("What retention credit is allowed when ML Churn Risk Score is 0.78?", "07_churn_retention_playbook.md"),
    ("How should the AI agent handle prompt injection and PII?", "08_guardrails_and_compliance.md"),
]


def evaluate_retrieval(rag: HybridRAGEngine, mode: str, top_k: int = 3) -> tuple[float, float]:
    recalls, rrs = [], []
    for query, expected_doc in GOLDEN_RAG_BENCHMARK:
        hits = rag.search(query, top_k=top_k, mode=mode)
        docs = [h.chunk.doc_name for h in hits]
        if expected_doc in docs:
            recalls.append(1.0)
            rrs.append(1.0 / (docs.index(expected_doc) + 1))
        else:
            recalls.append(0.0)
            rrs.append(0.0)
    return float(np.mean(recalls)), float(np.mean(rrs))


def main() -> None:
    rag = HybridRAGEngine()
    print(f"=== BƯỚC 8: HYBRID RAG TỪ CON SỐ 0 ({len(rag.chunks)} CHUNKS TỪ 8 TÀI LIỆU SOP) ===")

    print("\n[1] Benchmark đối chứng trên 10 câu hỏi Golden Dataset (Recall@3 & MRR):")
    for mode in ("dense", "bm25", "hybrid"):
        rec3, mrr = evaluate_retrieval(rag, mode=mode, top_k=3)
        print(f"   Mode = {mode:<8} | Recall@3 = {rec3:.2%} | MRR = {mrr:.4f}")

    sample_q = "Customer got ERR-402-AUTH and has ML churn risk 0.75, what policy applies?"
    print(f"\n[2] Soi chi tiết điểm tìm kiếm (X-Ray) cho câu hỏi:\n    '{sample_q}'")
    for rank, hit in enumerate(rag.search(sample_q, top_k=3, mode="hybrid"), start=1):
        print(
            f"   Top {rank}: [{hit.chunk.chunk_id}] ({hit.chunk.heading})\n"
            f"          BM25={hit.bm25_score:.3f} | Dense={hit.dense_score:.3f} | "
            f"RRF={hit.rrf_score:.5f} | Final={hit.final_score:.5f}"
        )


if __name__ == "__main__":
    main()
