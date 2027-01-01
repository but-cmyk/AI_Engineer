"""Bước 2: Tiền xử lý dữ liệu & Chống Data Leakage (viết thuần NumPy + Pandas).

Thứ tự bắt buộc:
  2.1. Chia Stratified Train / Val / Test TRƯỚC (70% / 15% / 15%)
  2.2. Học Median từ Train để điền NaN (+ cột cờ is_missing)
  2.3. Học ngưỡng 99% từ Train để cắt (clip) outlier
  2.4. One-Hot Encoding cho cột chữ plan_tier
  2.5. Học Mean & Std từ Train để chuẩn hóa Z-score: (x - mean) / std
"""

from pathlib import Path
import numpy as np
import pandas as pd

NUMERIC_COLS = [
    "tenure_months",
    "failed_payments_90d",
    "support_tickets_30d",
    "avg_response_hours",
    "nps_score",
    "days_since_last_login",
]
PLAN_TIERS = ["free", "starter", "pro", "enterprise"]


def stratified_split(
    df: pd.DataFrame, target_col: str, val_ratio: float = 0.15, test_ratio: float = 0.15, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bước 2.1: Chia Train / Val / Test giữ nguyên tỉ lệ nhãn 0/1 ở cả 3 tập."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    # Chia riêng trong từng nhóm nhãn (0 riêng, 1 riêng) rồi gộp lại -> tỉ lệ luôn đều
    for _, group in df.groupby(target_col):
        indices = group.index.to_numpy().copy()
        rng.shuffle(indices)
        n = len(indices)
        n_test = round(n * test_ratio)
        n_val = round(n * val_ratio)

        test_idx.extend(indices[:n_test])
        val_idx.extend(indices[n_test : n_test + n_val])
        train_idx.extend(indices[n_test + n_val :])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return (
        df.loc[train_idx].reset_index(drop=True),
        df.loc[val_idx].reset_index(drop=True),
        df.loc[test_idx].reset_index(drop=True),
    )


class ChurnPreprocessor:
    """Bộ tiền xử lý chỉ học thông số thống kê trên tập Train (chống Data Leakage)."""

    def __init__(self) -> None:
        self.medians_: dict[str, float] = {}
        self.response_cap_: float = 0.0
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None
        self.feature_names_: list[str] = []

    def _clean_and_encode(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()

        # Bước 2.2: Ghi nhận cờ thiếu dữ liệu TRƯỚC khi điền Median (vì việc thiếu cũng có thể mang tín hiệu)
        work["nps_is_missing"] = work["nps_score"].isna().astype(float)
        work["response_is_missing"] = work["avg_response_hours"].isna().astype(float)

        for col, med in self.medians_.items():
            work[col] = work[col].fillna(med)

        # Bước 2.3: Cắt outlier ở cột avg_response_hours theo ngưỡng trần 99% của tập Train
        work["avg_response_hours"] = work["avg_response_hours"].clip(upper=self.response_cap_)

        # Bước 2.4: One-Hot Encoding cho cột chữ plan_tier (4 cột 0/1 độc lập)
        for tier in PLAN_TIERS:
            work[f"tier_{tier}"] = (work["plan_tier"] == tier).astype(float)

        cols = (
            NUMERIC_COLS
            + ["nps_is_missing", "response_is_missing"]
            + [f"tier_{tier}" for tier in PLAN_TIERS]
        )
        return work[cols]

    def fit(self, train_df: pd.DataFrame) -> "ChurnPreprocessor":
        """CHỈ học các thông số thống kê trên tập Train."""
        self.medians_ = {col: float(train_df[col].median()) for col in NUMERIC_COLS}
        self.response_cap_ = float(train_df["avg_response_hours"].dropna().quantile(0.99))

        encoded_train = self._clean_and_encode(train_df)
        self.feature_names_ = list(encoded_train.columns)
        X = encoded_train.to_numpy(dtype=np.float64)

        # Bước 2.5: Học Mean & Std của Train để chuẩn hóa Z-score
        self.means_ = np.mean(X, axis=0)
        stds = np.std(X, axis=0)
        self.stds_ = np.where(stds < 1e-12, 1.0, stds)  # Tránh chia cho 0
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Áp dụng đúng các thông số đã học từ Train lên bất kỳ tập nào (Train/Val/Test)."""
        assert self.means_ is not None and self.stds_ is not None
        X = self._clean_and_encode(df).to_numpy(dtype=np.float64)
        return (X - self.means_) / self.stds_


def main() -> None:
    df = pd.read_csv("data/customers.csv")

    # 1. Chia dữ liệu TRƯỚC khi chạm vào bất kỳ thống kê nào
    train_df, val_df, test_df = stratified_split(df, target_col="churn_risk_label", seed=42)

    # 2. Fit CHỈ trên train_df, sau đó transform cả 3 tập
    prep = ChurnPreprocessor().fit(train_df)
    X_train = prep.transform(train_df)
    y_train = train_df["churn_risk_label"].to_numpy(dtype=np.int64)

    X_val = prep.transform(val_df)
    y_val = val_df["churn_risk_label"].to_numpy(dtype=np.int64)

    X_test = prep.transform(test_df)
    y_test = test_df["churn_risk_label"].to_numpy(dtype=np.int64)

    # 3. Lưu lại ma trận sạch để Bước 3 dùng trực tiếp
    out_path = Path("data/processed_churn.npz")
    np.savez(
        out_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_names=np.array(prep.feature_names_),
    )

    # 4. In kiểm chứng kết quả
    print("=== KIỂM CHỨNG BƯỚC 2: TIỀN XỬ LÝ & CHỐNG DATA LEAKAGE ===")
    print(f"1. Tỉ lệ churn giữ đều ở 3 tập:")
    print(f"   - Train: {len(y_train):,} dòng | churn = {y_train.mean():.4%}")
    print(f"   - Val  : {len(y_val):,} dòng | churn = {y_val.mean():.4%}")
    print(f"   - Test : {len(y_test):,} dòng | churn = {y_test.mean():.4%}")

    print(f"\n2. Thông số học được TỪ RIÊNG TẬP TRAIN:")
    print(f"   - Median nps_score          = {prep.medians_['nps_score']:.2f}")
    print(f"   - Median avg_response_hours = {prep.medians_['avg_response_hours']:.2f}h")
    print(f"   - Ngưỡng cắt outlier (99%)  = {prep.response_cap_:.2f}h (trước đó max là 496.81h!)")

    print(f"\n3. Kiểm tra sạch dữ liệu sau transform:")
    print(f"   - Tổng số NaN còn lại (Train/Val/Test): "
          f"{np.isnan(X_train).sum()} / {np.isnan(X_val).sum()} / {np.isnan(X_test).sum()}")
    print(f"   - Số chiều đặc trưng (features)       : {X_train.shape[1]} cột -> {prep.feature_names_}")
    print(f"   - Mean của X_train (gần 0)            : max |mean| = {np.abs(X_train.mean(axis=0)).max():.2e}")
    print(f"   - Std  của X_train (gần 1)            : min/max std = {X_train.std(axis=0).min():.4f} / {X_train.std(axis=0).max():.4f}")

    print(f"\n4. Ví dụ khách hàng đầu tiên trong Train sau khi biến thành vector số:")
    for name, val in zip(prep.feature_names_, X_train[0]):
        print(f"   {name:<22}: {val:+.3f}")

    print(f"\nĐã lưu dữ liệu sạch tại: {out_path.resolve()}")


if __name__ == "__main__":
    main()
