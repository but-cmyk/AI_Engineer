"""Bước 1: Tạo dữ liệu gốc (customers.csv) và quan sát dữ liệu trước khi làm AI.

Mục tiêu hiểu bản chất:
1. Mỗi khách hàng = 1 hàng (vector đặc trưng X) + 1 đáp án (nhãn y = churn_risk_label).
2. Quy luật ẩn sinh ra nhãn y dùng hàm Sigmoid: P(churn=1) = 1 / (1 + exp(-z)).
3. Cố ý gài dữ liệu thiếu (NaN) và giá trị ngoại lai (outlier) giống dữ liệu thật ngoài đời.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def create_customers_dataset(n_customers: int = 5000, seed: int = 42) -> pd.DataFrame:
    # Khởi tạo bộ sinh số ngẫu nhiên cố định seed=42 để chạy lại lần nào cũng ra kết quả giống hệt nhau
    rng = np.random.default_rng(seed)

    # --- 1. Sinh các cột đặc trưng (Features - X) ---
    plan_tier = rng.choice(
        ["free", "starter", "pro", "enterprise"],
        size=n_customers,
        p=[0.25, 0.35, 0.28, 0.12],
    )
    tenure_months = rng.integers(1, 61, size=n_customers)  # Số tháng đã sử dụng (1 -> 60)
    failed_payments_90d = rng.poisson(lam=0.45, size=n_customers)  # Số lần thanh toán lỗi trong 90 ngày
    support_tickets_30d = rng.poisson(lam=1.2, size=n_customers)   # Số ticket gửi hỗ trợ trong 30 ngày
    avg_response_hours = np.clip(
        rng.gamma(shape=2.2, scale=4.5, size=n_customers), 0.3, 96.0
    ).round(2)  # Thời gian chờ phản hồi trung bình (giờ)

    # Điểm hài lòng NPS (0 -> 10): càng nhiều ticket & lỗi thanh toán thì NPS càng có xu hướng giảm
    nps_score = np.clip(
        rng.normal(loc=7.4 - 0.55 * support_tickets_30d - 0.80 * failed_payments_90d, scale=1.8),
        0.0,
        10.0,
    ).round(1)
    days_since_last_login = np.clip(rng.exponential(scale=12.0, size=n_customers), 0, 120).astype(int)

    # --- 2. Quy luật ẩn sinh ra nhãn y (Ground Truth) ---
    # z là "điểm rủi ro tuyến tính" (log-odds): trọng số dương -> tăng rủi ro rời bỏ, âm -> giảm rủi ro
    tier_effect = np.select(
        [plan_tier == "free", plan_tier == "starter", plan_tier == "pro", plan_tier == "enterprise"],
        [+0.45, +0.15, -0.25, -0.60],
    )
    noise = rng.normal(0.0, 0.55, size=n_customers)  # Nhiễu tự nhiên vì hành vi con người không bao giờ 100% đoán trước được

    z = (
        -1.35
        + 0.85 * failed_payments_90d
        + 0.45 * support_tickets_30d
        + 0.045 * avg_response_hours
        - 0.38 * nps_score
        + 0.04 * days_since_last_login
        - 0.03 * tenure_months
        + tier_effect
        + noise
    )

    # Hàm Sigmoid biến điểm z từ (-vô cực, +vô cực) thành xác suất trong khoảng (0, 1)
    churn_prob = 1.0 / (1.0 + np.exp(-z))

    # Tung đồng xu theo xác suất churn_prob để ra nhãn 0 (ở lại) hoặc 1 (rời bỏ)
    churn_risk_label = (rng.random(n_customers) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(1, n_customers + 1)],
            "plan_tier": plan_tier,
            "tenure_months": tenure_months,
            "failed_payments_90d": failed_payments_90d,
            "support_tickets_30d": support_tickets_30d,
            "avg_response_hours": avg_response_hours,
            "nps_score": nps_score,
            "days_since_last_login": days_since_last_login,
            "churn_risk_label": churn_risk_label,
        }
    )

    # --- 3. Gài "rác thực tế" (dữ liệu thiếu & outlier) để xử lý ở Bước 2 ---
    miss_nps = rng.choice(n_customers, size=int(0.05 * n_customers), replace=False)   # 5% thiếu NPS
    miss_resp = rng.choice(n_customers, size=int(0.04 * n_customers), replace=False)  # 4% thiếu thời gian phản hồi
    outliers = rng.choice(n_customers, size=int(0.005 * n_customers), replace=False)  # 0.5% bị lỗi hệ thống ghi nhầm 200-500 giờ

    df.loc[miss_nps, "nps_score"] = np.nan
    df.loc[miss_resp, "avg_response_hours"] = np.nan
    df.loc[outliers, "avg_response_hours"] = rng.uniform(200.0, 500.0, size=len(outliers)).round(2)

    return df


def main() -> None:
    out_path = Path("data/customers.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = create_customers_dataset(n_customers=5000, seed=42)
    df.to_csv(out_path, index=False)

    print(f"Đã lưu dữ liệu tại: {out_path.resolve()}")
    print(f"Kích thước bảng  : {df.shape[0]:,} hàng x {df.shape[1]} cột\n")

    print("--- 5 dòng dữ liệu đầu tiên ---")
    with pd.option_context("display.max_columns", None, "display.width", 140):
        print(df.head())

    print("\n--- Tỉ lệ nhãn mục tiêu (churn_risk_label) ---")
    print(df["churn_risk_label"].value_counts(normalize=True).rename("tỉ lệ").round(4))

    print("\n--- Các cột bị thiếu dữ liệu (NaN) ---")
    missing = df.isna().sum()
    print(missing[missing > 0])

    print("\n--- Kiểm tra outlier ở cột avg_response_hours ---")
    print(
        f"min={df['avg_response_hours'].min():.2f}h | "
        f"median={df['avg_response_hours'].median():.2f}h | "
        f"max={df['avg_response_hours'].max():.2f}h"
    )


if __name__ == "__main__":
    main()
