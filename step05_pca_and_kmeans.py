"""Bước 5: Học không giám sát (Unsupervised Learning) — Tự viết PCA bằng SVD & K-Means phân nhóm khách hàng.

Điểm cốt lõi:
  1. Giấu hoàn toàn cột đáp án `churn_risk_label` — chỉ đưa dữ liệu hành vi X cho máy.
  2. Tự viết PCA từ đầu bằng phân rã SVD (X_c = U @ S @ V^T), kiểm chứng trục vuông góc & phương sai giữ lại.
  3. Chạy K-Means chọn số cụm k bằng Inertia + Silhouette Score, rồi mới "lật bài" xem tỉ lệ churn thật của từng nhóm!
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


class PCAFromScratch:
    """Principal Component Analysis tự viết bằng Singular Value Decomposition (SVD)."""

    def __init__(self, n_components: int) -> None:
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "PCAFromScratch":
        # 1. Dịch tâm dữ liệu về gốc 0
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_

        # 2. Phân rã SVD: X_c = U @ diag(S) @ V^T
        #    Hàng của V^T là các trục chính trực giao (vuông góc từng đôi một)
        _, singular_values, vt = np.linalg.svd(X_centered, full_matrices=False)

        # 3. Phương sai trên mỗi trục tỉ lệ thuận với bình phương giá trị kỳ dị S^2
        variances = (singular_values**2) / (len(X) - 1)
        total_var = float(np.sum(variances))

        self.components_ = vt[: self.n_components]
        self.explained_variance_ratio_ = variances[: self.n_components] / total_var
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.components_ is not None
        return (X - self.mean_) @ self.components_.T


def main() -> None:
    # =========================================================================
    # PHẦN 1: TỰ VIẾT PCA BẰNG SVD TRÊN MA TRẬN 12 CHIỀU TỪ BƯỚC 2
    # =========================================================================
    data = np.load("data/processed_churn.npz", allow_pickle=True)
    X_train = data["X_train"]
    feature_names = list(data["feature_names"])

    pca = PCAFromScratch(n_components=4).fit(X_train)
    assert pca.components_ is not None and pca.explained_variance_ratio_ is not None

    # Kiểm chứng tính trực giao của các trục chính: V @ V^T phải bằng ma trận đơn vị I
    ortho_error = float(np.max(np.abs(pca.components_ @ pca.components_.T - np.eye(4))))

    print("=== 1. PCA TỰ VIẾT BẰNG SVD (NÉN 12 CHIỀU -> 4 CHIỀU) ===")
    print(f"   Kiểm tra các trục vuông góc (max |V @ V^T - I|): {ortho_error:.2e}  (== 0 -> CHUẨN!)")
    for i, ratio in enumerate(pca.explained_variance_ratio_, start=1):
        print(f"   Trục chính PC{i}: giữ lại {ratio:.2%} tổng thông tin")
    print(f"   -> Tổng cộng 4 trục đầu giữ lại: {pca.explained_variance_ratio_.sum():.2%} thông tin (từ 12 cột gốc)")

    # Soi xem trục PC1 (quan trọng nhất) thực chất đang gom những cột nào lại với nhau
    pc1_weights = pca.components_[0]
    top_pc1 = np.argsort(np.abs(pc1_weights))[::-1][:4]
    print("\n   Trục PC1 được tạo nên mạnh nhất từ 4 cột:")
    for idx in top_pc1:
        print(f"      {feature_names[idx]:<22}: {pc1_weights[idx]:+.3f}")

    # =========================================================================
    # PHẦN 2: K-MEANS PHÂN NHÓM HÀNH VI KHÁCH HÀNG (KHÔNG NHÌN NHÃN CHURN!)
    # =========================================================================
    df = pd.read_csv("data/customers.csv")
    behavior_cols = [
        "tenure_months",
        "failed_payments_90d",
        "support_tickets_30d",
        "avg_response_hours",
        "nps_score",
        "days_since_last_login",
    ]

    # Chuẩn bị ma trận hành vi sạch + chuẩn hóa thang đo (bắt buộc vì K-Means dùng khoảng cách Euclid)
    work = df[behavior_cols].copy()
    for col in behavior_cols:
        work[col] = work[col].fillna(work[col].median())
    work["avg_response_hours"] = work["avg_response_hours"].clip(upper=work["avg_response_hours"].quantile(0.99))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(work.to_numpy(dtype=np.float64))

    print("\n=== 2. CHỌN SỐ CỤM k BẰNG INERTIA (ELBOW) & SILHOUETTE SCORE ===")
    best_k, best_sil = 2, -1.0
    for k in (2, 3, 4, 5, 6):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels, sample_size=2000, random_state=42))
        print(f"   k={k} | Inertia = {km.inertia_:9.1f} | Silhouette = {sil:.4f}")
        if sil > best_sil:
            best_sil, best_k = sil, k

    print(f"\n   -> Chọn k={best_k} (Silhouette cao nhất = {best_sil:.4f})")

    # Fit K-Means cuối cùng và lưu artifact
    final_km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X_scaled)
    df["cluster_id"] = final_km.labels_

    out_path = Path("artifacts/customer_segmenter.joblib")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"kmeans": final_km, "scaler": scaler, "features": behavior_cols}, out_path)

    # =========================================================================
    # PHẦN 3: "LẬT BÀI" — XEM CHÂN DUNG TỪNG CỤM & TỈ LỆ CHURN THỰC TẾ
    # =========================================================================
    print("\n=== 3. CHÂN DUNG TỪNG NHÓM KHÁCH HÀNG (LẬT BÀI TỈ LỆ CHURN THẬT) ===")
    summary = (
        df.groupby("cluster_id")
        .agg(
            so_khach=("customer_id", "count"),
            tenure_tb=("tenure_months", "mean"),
            loi_tt_tb=("failed_payments_90d", "mean"),
            ticket_tb=("support_tickets_30d", "mean"),
            nps_tb=("nps_score", "mean"),
            ngay_ko_login=("days_since_last_login", "mean"),
            ti_le_churn=("churn_risk_label", "mean"),
        )
        .round(3)
    )
    with pd.option_context("display.max_columns", None, "display.width", 120):
        print(summary)

    print(f"\nĐã lưu K-Means segmenter tại: {out_path.resolve()}")


if __name__ == "__main__":
    main()
