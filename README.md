# OpsMind AI — Hệ thống AI Engineering End-to-End (12 Bước Từ Con Số 0)

Dự án xây dựng từ đầu tới cuối theo triết lý **"No Black-Box First"** — mỗi file tương ứng đúng 1 bước, tự code bản chất trước rồi mới kết nối thành hệ thống AI hoàn chỉnh.

## Bản đồ 12 bước (chạy tuần tự từ Bước 1 → Bước 12)

| Bước | File | Nội dung cốt lõi |
| :--- | :--- | :--- |
| **1** | `step01_create_data.py` | Sinh `data/customers.csv` (5.000 khách hàng, quy luật Sigmoid + nhiễu + NaN & outlier). |
| **2** | `step02_preprocess.py` | Stratified Split 70/15/15 trước → Median Impute → Clip 99% → One-Hot → Z-score (chống Data Leakage). |
| **3** | `step03_logreg_scratch.py` | Tự viết Logistic Regression & Gradient Descent bằng NumPy thuần + Numerical Gradient Check (`1e-11`). |
| **4** | `step04_ml_benchmark_and_tuning.py` | Threshold Tuning trên Val, đo PR-AUC / ROC-AUC / Brier Score, đấu 4 họ ML → lưu `artifacts/churn_model.joblib`. |
| **5** | `step05_pca_and_kmeans.py` | Học không giám sát: tự viết PCA bằng SVD + K-Means phân cụm hành vi khách hàng. |
| **6** | `step06_create_tickets_and_kb.py` | Tạo `data/tickets.csv`, SQLite `data/opsmind.db` (customers/orders/tickets), và 8 tài liệu SOP Markdown. |
| **7** | `step07_pytorch_transformer.py` | PyTorch từ đầu: Self-Attention Mini-Transformer phân loại Ticket (`<1ms` CPU) + Mini-GPT (Causal Attention). |
| **8** | `step08_hybrid_rag_scratch.py` | Hybrid RAG từ đầu: Markdown Chunker + BM25 (Inverted Index) + Dense SVD Vector + RRF + Reranker + Benchmark. |
| **9** | `step09_agent_and_guardrails.py` | AI Agent nối toàn bộ 5 Tools (PyTorch + ML + SQLite + Hybrid RAG + Calculator) + Guardrails (PII & Injection) + Gemini API. |
| **10** | `step10_eval_and_drift.py` | Evaluation Harness (Recall@3, MRR, NDCG@3, Safety/Grounding) & Statistical Data Drift Monitor (PSI + KS-Test). |
| **11** | `step11_fastapi_and_xray_ui.py` | FastAPI Production Backend + Semantic Cache + Observability Metrics + Web X-Ray Inspector UI. |
| **12** | `tests/test_end_to_end.py`, `Dockerfile`, `docker-compose.yml` | Kiểm thử End-to-End bằng `pytest` & đóng gói Docker sẵn sàng deploy. |

## Cách chạy Web X-Ray UI & Kết nối Gemini API

```powershell
# (Tùy chọn) Copy .env.example -> .env và dán GEMINI_API_KEY của bạn vào
Copy-Item .env.example .env

# Khởi động FastAPI + Web X-Ray UI tại http://127.0.0.1:8000
.\.venv\Scripts\uvicorn.exe step11_fastapi_and_xray_ui:app --reload --port 8000

# Chạy toàn bộ kiểm thử End-to-End
.\.venv\Scripts\pytest.exe -v tests/test_end_to_end.py
```
