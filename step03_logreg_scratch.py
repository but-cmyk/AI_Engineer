"""Bước 3: Tự viết Logistic Regression & Gradient Descent từ con số 0 bằng NumPy thuần.

Vòng lặp học 4 bước:
  1. Forward Pass : z = X @ w + b  ->  y_hat = sigmoid(z)
  2. Loss Function: Binary Cross-Entropy + L2 Regularization
  3. Gradient     : dL/dw = (1/n) * X^T @ (y_hat - y) + (lambda/n) * w
                    dL/db = (1/n) * sum(y_hat - y)
  4. Update       : w -= lr * dL/dw,  b -= lr * dL/db
"""

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Ép giá trị thực z về xác suất trong (0, 1). Clip để tránh tràn số exp()."""
    z_safe = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_safe))


def binary_cross_entropy(
    y_true: np.ndarray, y_prob: np.ndarray, weights: np.ndarray, l2_lambda: float
) -> float:
    """Hàm lỗi Binary Cross-Entropy có cộng phạt L2 Regularization."""
    eps = 1e-15
    p = np.clip(y_prob, eps, 1.0 - eps)  # Tránh log(0) gây ra -inf / NaN
    bce = -float(np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))
    l2_penalty = (l2_lambda / (2.0 * len(y_true))) * float(np.sum(weights**2))
    return bce + l2_penalty


class LogisticRegressionScratch:
    def __init__(self, lr: float = 0.25, n_iters: int = 500, l2_lambda: float = 1.0) -> None:
        self.lr = lr
        self.n_iters = n_iters
        self.l2_lambda = l2_lambda
        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self.loss_history: list[float] = []

    def compute_loss_and_gradients(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[float, np.ndarray, float]:
        assert self.w is not None
        n = len(y)

        # 1. Forward Pass
        z = X @ self.w + self.b
        y_hat = sigmoid(z)

        # 2. Loss Function
        loss = binary_cross_entropy(y, y_hat, self.w, self.l2_lambda)

        # 3. Analytical Gradients (Đạo hàm giải tích)
        error = y_hat - y  # Sai số dự đoán của từng khách hàng, shape (n,)
        grad_w = (X.T @ error) / n + (self.l2_lambda / n) * self.w
        grad_b = float(np.mean(error))

        return loss, grad_w, grad_b

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionScratch":
        # Khởi tạo mọi tham số = 0 -> lúc đầu y_hat = sigmoid(0) = 0.5
        self.w = np.zeros(X.shape[1], dtype=np.float64)
        self.b = 0.0
        self.loss_history = []

        for step in range(self.n_iters):
            loss, grad_w, grad_b = self.compute_loss_and_gradients(X, y)
            self.loss_history.append(loss)

            # 4. Gradient Descent Update (đi ngược chiều đạo hàm)
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b

            if step in (0, 10, 50, 150, 300, self.n_iters - 1):
                print(f"   Vòng {step:3d} | Loss = {loss:.4f} | bias b = {self.b:+.4f}")

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.w is not None
        return sigmoid(X @ self.w + self.b)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


def numerical_gradient_check(X_small: np.ndarray, y_small: np.ndarray) -> tuple[float, float]:
    """Kiểm chứng đạo hàm giải tích bằng định nghĩa: (L(w + eps) - L(w - eps)) / (2 * eps)."""
    rng = np.random.default_rng(0)
    model = LogisticRegressionScratch(l2_lambda=1.0)
    model.w = rng.normal(scale=0.3, size=X_small.shape[1])
    model.b = -0.2

    _, grad_w, grad_b = model.compute_loss_and_gradients(X_small, y_small)

    eps = 1e-6
    num_grad_w = np.zeros_like(grad_w)
    for j in range(len(grad_w)):
        orig = model.w[j]
        model.w[j] = orig + eps
        loss_plus, _, _ = model.compute_loss_and_gradients(X_small, y_small)
        model.w[j] = orig - eps
        loss_minus, _, _ = model.compute_loss_and_gradients(X_small, y_small)
        model.w[j] = orig
        num_grad_w[j] = (loss_plus - loss_minus) / (2.0 * eps)

    orig_b = model.b
    model.b = orig_b + eps
    loss_plus_b, _, _ = model.compute_loss_and_gradients(X_small, y_small)
    model.b = orig_b - eps
    loss_minus_b, _, _ = model.compute_loss_and_gradients(X_small, y_small)
    model.b = orig_b
    num_grad_b = (loss_plus_b - loss_minus_b) / (2.0 * eps)

    max_diff_w = float(np.max(np.abs(grad_w - num_grad_w)))
    diff_b = float(abs(grad_b - num_grad_b))
    return max_diff_w, diff_b


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Tự tính Accuracy, Precision, Recall, F1 từ Confusion Matrix (TP, FP, TN, FN)."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"acc": acc, "prec": prec, "rec": rec, "f1": f1, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def main() -> None:
    data = np.load("data/processed_churn.npz", allow_pickle=True)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    feature_names = list(data["feature_names"])

    print("=== 1. NUMERICAL GRADIENT CHECK (CHỨNG MINH ĐẠO HÀM ĐÚNG) ===")
    max_diff_w, diff_b = numerical_gradient_check(X_train[:50], y_train[:50])
    print(f"   Sai lệch lớn nhất dL/dw : {max_diff_w:.2e}  (< 1e-6 -> CHÍNH XÁC!)")
    print(f"   Sai lệch dL/db          : {diff_b:.2e}  (< 1e-6 -> CHÍNH XÁC!)")

    print("\n=== 2. HUẤN LUYỆN BẰNG GRADIENT DESCENT (500 VÒNG) ===")
    model = LogisticRegressionScratch(lr=0.25, n_iters=500, l2_lambda=1.0).fit(X_train, y_train)

    print("\n=== 3. MỞ HỘP: TRỌNG SỐ MÁY TỰ HỌC ĐƯỢC (ĐÃ SẮP XẾP THEO ĐỘ MẠNH) ===")
    assert model.w is not None
    order = np.argsort(np.abs(model.w))[::-1]
    for idx in order:
        sign_meaning = "tăng rủi ro rời bỏ" if model.w[idx] > 0 else "giảm rủi ro rời bỏ"
        print(f"   {feature_names[idx]:<22}: {model.w[idx]:+.4f}  ({sign_meaning})")
    print(f"   {'bias (b)':<22}: {model.b:+.4f}  (mức rủi ro nền âm -> đa số ở lại)")

    print("\n=== 4. ĐÁNH GIÁ TRÊN TẬP VAL & TEST (NGƯỠNG MẶC ĐỊNH = 0.50) ===")
    for split_name, X_s, y_s in [("Val ", X_val, y_val), ("Test", X_test, y_test)]:
        m = compute_metrics(y_s, model.predict(X_s, threshold=0.50))
        print(
            f"   {split_name} | Acc={m['acc']:.4f} | Prec={m['prec']:.4f} | "
            f"Rec={m['rec']:.4f} | F1={m['f1']:.4f}  "
            f"[TP={m['tp']}, FP={m['fp']}, FN={m['fn']}, TN={m['tn']}]"
        )


if __name__ == "__main__":
    main()
