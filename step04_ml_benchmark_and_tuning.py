"""Bước 4: Threshold Tuning, Thước đo mất cân bằng (PR-AUC, Brier) & So sánh 4 họ mô hình ML.

Điểm cốt lõi:
  1. Quét ngưỡng (Threshold Tuning) CHỈ trên tập Validation để tối ưu F1.
  2. So sánh ROC-AUC, PR-AUC, F1 và Brier Score (độ chuẩn xác suất) trên cùng 1 tập Test.
  3. Lưu model thắng cuộc xuống đĩa (artifacts/churn_model.joblib) để AI Agent dùng ở các bước sau.
"""

from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from step03_logreg_scratch import LogisticRegressionScratch


def find_best_f1_threshold(y_val: np.ndarray, val_prob: np.ndarray) -> float:
    """Quét ngưỡng t từ 0.10 -> 0.90 CHỈ trên tập Val để tìm ngưỡng tối ưu F1."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.10, 0.90, 81):
        preds = (val_prob >= t).astype(int)
        score = float(f1_score(y_val, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 2)


def get_positive_proba(model, X: np.ndarray) -> np.ndarray:
    """Lấy xác suất lớp 1 thống nhất cho cả model NumPy tự viết và Scikit-learn."""
    proba = model.predict_proba(X)
    return proba[:, 1] if proba.ndim == 2 else proba


def main() -> None:
    data = np.load("data/processed_churn.npz", allow_pickle=True)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    feature_names = list(data["feature_names"])

    # Khởi tạo 5 cấu hình đối chứng
    numpy_lr = LogisticRegressionScratch(lr=0.25, n_iters=500, l2_lambda=1.0)
    # Tắt log vòng lặp bằng cách gọi fit trực tiếp một lần rồi dùng chung cho 2 dòng đầu
    print("=== HUẤN LUYỆN CÁC MÔ HÌNH TRÊN CÙNG TẬP TRAIN (3,500 DÒNG) ===")
    numpy_lr.fit(X_train, y_train)

    candidates = [
        ("NumPy_LogReg (Thr=0.50)", numpy_lr, False, True),
        ("NumPy_LogReg (Tuned Thr)", numpy_lr, True, True),
        (
            "Sklearn_LogReg (balanced)",
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
            True,
            False,
        ),
        (
            "RandomForest (balanced)",
            RandomForestClassifier(
                n_estimators=200, max_depth=8, min_samples_leaf=10, class_weight="balanced", random_state=42, n_jobs=-1
            ),
            True,
            False,
        ),
        (
            "HistGradBoost (balanced)",
            HistGradientBoostingClassifier(
                max_iter=200, max_depth=5, learning_rate=0.05, min_samples_leaf=20, class_weight="balanced", random_state=42
            ),
            True,
            False,
        ),
    ]

    print("\n=== BẢNG ĐỐI CHỨNG TRÊN TẬP VAL & TEST ===")
    header = f"{'Model':<27} {'Thr':>5} {'ValROC':>7} {'ValPR':>7} {'TestPR':>7} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Brier':>7}"
    print(header)
    print("-" * len(header))

    best_score = -1.0
    winner_bundle = None

    for name, model, tune_thr, already_fitted in candidates:
        if not already_fitted:
            model.fit(X_train, y_train)

        val_prob = get_positive_proba(model, X_val)
        test_prob = get_positive_proba(model, X_test)

        # Bước cốt lõi: chỉ tune threshold trên VAL, không bao giờ chạm TEST
        thr = find_best_f1_threshold(y_val, val_prob) if tune_thr else 0.50
        test_pred = (test_prob >= thr).astype(int)

        val_roc = roc_auc_score(y_val, val_prob)
        val_pr = average_precision_score(y_val, val_prob)
        test_pr = average_precision_score(y_test, test_prob)
        prec = precision_score(y_test, test_pred, zero_division=0)
        rec = recall_score(y_test, test_pred, zero_division=0)
        f1 = f1_score(y_test, test_pred, zero_division=0)
        brier = brier_score_loss(y_test, test_prob)

        print(
            f"{name:<27} {thr:>5.2f} {val_roc:>7.4f} {val_pr:>7.4f} "
            f"{test_pr:>7.4f} {prec:>6.3f} {rec:>6.3f} {f1:>6.3f} {brier:>7.4f}"
        )

        # Chọn model thắng theo Val PR-AUC (ưu tiên bản đã tune ngưỡng nếu hòa)
        if tune_thr and val_pr > best_score:
            best_score = val_pr
            winner_bundle = {
                "model_name": name,
                "model": model,
                "threshold": thr,
                "feature_names": feature_names,
                "test_f1": float(f1),
                "test_pr_auc": float(test_pr),
                "test_brier": float(brier),
            }

    # So sánh trực tiếp số khách bị bỏ sót (FN) trước và sau khi tune ngưỡng trên tập Test
    assert winner_bundle is not None
    base_pred = (get_positive_proba(numpy_lr, X_test) >= 0.50).astype(int)
    win_pred = (get_positive_proba(winner_bundle["model"], X_test) >= winner_bundle["threshold"]).astype(int)
    fn_before = int(np.sum((y_test == 1) & (base_pred == 0)))
    fn_after = int(np.sum((y_test == 1) & (win_pred == 0)))
    tp_before = int(np.sum((y_test == 1) & (base_pred == 1)))
    tp_after = int(np.sum((y_test == 1) & (win_pred == 1)))

    print("\n=== SO SÁNH SỐ KHÁCH SẮP RỜI BỎ BẮT ĐƯỢC TRÊN TẬP TEST (TỔNG 89 KHÁCH CHURN) ===")
    print(f"   Trước khi tune (Thr=0.50) : Bắt được {tp_before}/89 | Bỏ sót {fn_before} khách")
    print(
        f"   Sau khi tune   (Thr={winner_bundle['threshold']:.2f}) : "
        f"Bắt được {tp_after}/89 | Bỏ sót {fn_after} khách"
    )

    out_path = Path("artifacts/churn_model.joblib")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner_bundle, out_path)
    print(f"\n-> Đã chọn & lưu model thắng cuộc [{winner_bundle['model_name']}] tại: {out_path.resolve()}")


if __name__ == "__main__":
    main()
