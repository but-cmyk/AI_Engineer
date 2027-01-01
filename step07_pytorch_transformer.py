"""Bước 7: Deep Learning bằng PyTorch — Tự viết Self-Attention Transformer & Mini-GPT từ con số 0.

Gồm 2 phần (chạy hoàn toàn trên CPU trong ~10 giây):
  1. MiniTransformerClassifier: Tự viết Scaled Dot-Product Self-Attention (softmax(QK^T / sqrt(d_k)) V)
     để phân loại 6 loại Intent của 2,400 ticket -> đo F1, Latency (ms), soi Attention Weights
     và lưu `artifacts/ticket_transformer.pt` cho AI Agent (Bước 9).
  2. MiniGPT (Causal Self-Attention): Tự viết Decoder-only Transformer với mặt nạ nhân quả (tril)
     học dự đoán token tiếp theo (Next-Token Prediction) để hiểu tận gốc bên trong Gemini/GPT.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score


def tokenize_text(text: str) -> list[str]:
    return re.findall(r"[a-z0-9\-]+", text.lower())


class SimpleVocab:
    """Từ điển ánh xạ từ -> số nguyên (0=<PAD>, 1=<UNK>)."""

    def __init__(self, max_vocab: int = 1000) -> None:
        self.max_vocab = max_vocab
        self.token_to_id: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
        self.id_to_token: dict[int, str] = {0: "<PAD>", 1: "<UNK>"}

    def fit(self, texts: list[str]) -> SimpleVocab:
        counts = Counter(tok for t in texts for tok in tokenize_text(t))
        for tok, _ in counts.most_common(self.max_vocab - 2):
            idx = len(self.token_to_id)
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok
        return self

    def encode(self, text: str, max_len: int = 24) -> list[int]:
        ids = [self.token_to_id.get(tok, 1) for tok in tokenize_text(text)[:max_len]]
        return ids + [0] * (max_len - len(ids))


class ScaledDotProductSelfAttention(nn.Module):
    """Lõi của mọi Transformer: Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V."""

    def __init__(self, d_model: int, causal: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.causal = causal
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(
        self, x: torch.Tensor, pad_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, seq_len, d_model)
        B, T, D = x.shape
        Q, K, V = self.w_q(x), self.w_k(x), self.w_v(x)
        scores = (Q @ K.transpose(-2, -1)) / (D**0.5)  # (B, T, T)

        if self.causal:
            # Mặt nạ nhân quả (tam giác dưới): token t CHỈ được nhìn token <= t (không nhìn tương lai)
            causal_mask = torch.tril(torch.ones(T, T, device=x.device)).bool()
            scores = scores.masked_fill(~causal_mask, -1e9)

        if pad_mask is not None:
            # Che các vị trí <PAD> để Attention không phí trọng số vào ô đệm
            scores = scores.masked_fill(~pad_mask.unsqueeze(1), -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        out = self.w_o(attn_weights @ V)
        return out, attn_weights


class MiniTransformerClassifier(nn.Module):
    """Encoder-style Mini-Transformer phân loại Intent của ticket khách hàng."""

    def __init__(
        self, vocab_size: int, num_classes: int, d_model: int = 48, max_len: int = 24
    ) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.attn = ScaledDotProductSelfAttention(d_model, causal=False)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
        pad_mask = input_ids != 0  # True ở token thật, False ở <PAD>

        x = self.token_emb(input_ids) + self.pos_emb(positions)
        attn_out, attn_weights = self.attn(x, pad_mask=pad_mask)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))

        # Mean Pooling chỉ tính trên token thật (bỏ qua <PAD>)
        mask_f = pad_mask.unsqueeze(-1).float()
        pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        logits = self.classifier(pooled)
        return logits, attn_weights


class MiniGPT(nn.Module):
    """Decoder-only Mini-GPT tự viết để hiểu cơ chế Next-Token Prediction của LLM."""

    def __init__(self, vocab_size: int, d_model: int = 48, block_size: int = 16) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.attn = ScaledDotProductSelfAttention(d_model, causal=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0).expand(B, T)
        x = self.token_emb(idx) + self.pos_emb(pos)
        attn_out, _ = self.attn(x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return self.lm_head(x)

    @torch.no_grad()
    def generate(self, start_ids: list[int], max_new_tokens: int = 10, temperature: float = 0.8) -> list[int]:
        ids = list(start_ids)
        for _ in range(max_new_tokens):
            context = torch.tensor([ids[-self.block_size :]], dtype=torch.long)
            logits = self(context)[0, -1, :] / max(temperature, 1e-5)
            probs = F.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
            ids.append(next_id)
        return ids


def train_ticket_classifier() -> None:
    torch.manual_seed(42)
    df = pd.read_csv("data/tickets.csv")
    labels = sorted(df["intent"].unique().tolist())
    label_to_id = {lbl: i for i, lbl in enumerate(labels)}
    id_to_label = {i: lbl for lbl, i in label_to_id.items()}

    # Chia Train / Test (80 / 20)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(df))
    split = int(0.8 * len(df))
    train_df = df.iloc[perm[:split]].reset_index(drop=True)
    test_df = df.iloc[perm[split:]].reset_index(drop=True)

    vocab = SimpleVocab(max_vocab=1000).fit(train_df["text"].tolist())
    max_len = 24

    X_train = torch.tensor([vocab.encode(t, max_len) for t in train_df["text"]], dtype=torch.long)
    y_train = torch.tensor([label_to_id[y] for y in train_df["intent"]], dtype=torch.long)
    X_test = torch.tensor([vocab.encode(t, max_len) for t in test_df["text"]], dtype=torch.long)
    y_test = torch.tensor([label_to_id[y] for y in test_df["intent"]], dtype=torch.long)

    model = MiniTransformerClassifier(len(vocab.token_to_id), len(labels), d_model=48, max_len=max_len)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()

    print("=== 1. HUẤN LUYỆN MINI-TRANSFORMER (PYTORCH SELF-ATTENTION) TRÊN CPU ===")
    batch_size = 64
    for epoch in range(1, 13):
        model.train()
        idx_perm = torch.randperm(len(X_train))
        total_loss = 0.0
        for start in range(0, len(X_train), batch_size):
            b_idx = idx_perm[start : start + batch_size]
            optimizer.zero_grad()
            logits, _ = model(X_train[b_idx])
            loss = criterion(logits, y_train[b_idx])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(b_idx)

        if epoch in (1, 4, 8, 12):
            model.eval()
            with torch.no_grad():
                test_logits, _ = model(X_test)
                preds = test_logits.argmax(dim=-1).numpy()
                macro_f1 = f1_score(y_test.numpy(), preds, average="macro")
            print(f"   Epoch {epoch:2d} | Train Loss = {total_loss / len(X_train):.4f} | Test Macro-F1 = {macro_f1:.4f}")

    # Đo độ trễ suy luận (Latency) và soi Attention Weights trên 1 câu mẫu
    model.eval()
    sample_text = "Production warehouse sync failing with ERR-503-SYNC timeout for 45 minutes"
    sample_ids = torch.tensor([vocab.encode(sample_text, max_len)], dtype=torch.long)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits, attn_w = model(sample_ids)
        probs = F.softmax(logits, dim=-1)[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_id = int(probs.argmax().item())
    tokens = tokenize_text(sample_text)[:max_len]
    # Tổng trọng số Attention nhận được của từng token
    token_importance = attn_w[0, : len(tokens), : len(tokens)].mean(dim=0).numpy()
    top_toks = sorted(zip(tokens, token_importance), key=lambda x: x[1], reverse=True)[:4]

    print(f"\n=== 2. KIỂM TRA SUY LUẬN & SOI SELF-ATTENTION ===")
    print(f"   Ticket   : {sample_text}")
    print(f"   Dự đoán  : {id_to_label[pred_id]} (confidence={float(probs[pred_id]):.4f}) | Latency = {latency_ms:.2f} ms")
    print(f"   Từ khóa được Self-Attention chú ý nhất: {[(w, round(float(s), 3)) for w, s in top_toks]}")

    # Lưu artifact để AI Agent (Bước 9) dùng trực tiếp
    out_path = Path("artifacts/ticket_transformer.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "token_to_id": vocab.token_to_id,
            "id_to_label": id_to_label,
            "d_model": 48,
            "max_len": max_len,
        },
        out_path,
    )
    print(f"   -> Đã lưu PyTorch Transformer tại: {out_path.resolve()}")


def demo_mini_gpt() -> None:
    """Phần 2: Tự train 1 Mini-GPT siêu nhỏ trên văn bản SOP để thấy bản chất Next-Token Prediction."""
    torch.manual_seed(42)
    kb_texts = [p.read_text(encoding="utf-8") for p in sorted(Path("data/knowledge_base").glob("*.md"))]
    corpus = " ".join(kb_texts)
    tokens = tokenize_text(corpus)

    vocab = SimpleVocab(max_vocab=600).fit([corpus])
    data_ids = [vocab.token_to_id.get(t, 1) for t in tokens]

    block_size = 12
    xs, ys = [], []
    for i in range(len(data_ids) - block_size):
        xs.append(data_ids[i : i + block_size])
        ys.append(data_ids[i + 1 : i + block_size + 1])  # Dịch sang phải 1 vị trí (Next-Token!)

    X = torch.tensor(xs, dtype=torch.long)
    Y = torch.tensor(ys, dtype=torch.long)

    gpt = MiniGPT(len(vocab.token_to_id), d_model=48, block_size=block_size)
    opt = torch.optim.AdamW(gpt.parameters(), lr=5e-3)

    print("\n=== 3. MINI-GPT TỪ CON SỐ 0 (CAUSAL SELF-ATTENTION + NEXT-TOKEN PREDICTION) ===")
    for step in range(1, 81):
        idx = torch.randint(0, len(X), (64,))
        logits = gpt(X[idx])
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), Y[idx].view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (1, 40, 80):
            print(f"   Step {step:2d} | Next-Token Cross-Entropy Loss = {loss.item():.4f}")

    prompt = "duplicate charges error code"
    start_ids = [vocab.token_to_id.get(t, 1) for t in tokenize_text(prompt)]
    gen_ids = gpt.generate(start_ids, max_new_tokens=10, temperature=0.5)
    gen_text = " ".join(vocab.id_to_token.get(i, "<UNK>") for i in gen_ids)
    print(f"   Prompt  : '{prompt}'")
    print(f"   Mini-GPT sinh tiếp: '{gen_text}'")


if __name__ == "__main__":
    train_ticket_classifier()
    demo_mini_gpt()
