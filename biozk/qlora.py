"""Integer-exact quantized LoRA head with bounded SGD.

All training arithmetic happens on a fixed-point grid with global scale
S = 2^8: a quantized tensor q represents the real value q / S. Per-tensor
amplitude scales are used only at initialization; from then on the model
trains purely on the integer grid, which is exactly the semantics the
Halo2 circuit reproduces (multiplications, additions, floor division by
constants S and S^2, and range checks).
"""

from __future__ import annotations

import numpy as np

S = 1 << 8
INT8_MIN, INT8_MAX = -127, 127


def quantize_int8(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Symmetric int8 quantization with a per-tensor amplitude scale."""
    amplitude = float(np.max(np.abs(x))) if x.size else 0.0
    scale = amplitude / INT8_MAX if amplitude > 0 else 1.0
    quantized = np.clip(np.round(x / scale), INT8_MIN, INT8_MAX).astype(np.int64)
    return quantized, scale


class QuantizedLoRALinear:
    """y = W x + (B A) x, integer fixed-point on the S-grid.

    Forward:  y_q = (x_q W_q^T * S + x_q A_q^T B_q^T) // S^2
    Gradients follow the same integer semantics with constant divisors.
    """

    def __init__(self, in_features: int, out_features: int, rank: int, seed: int):
        if rank > min(in_features, out_features):
            raise ValueError("rank exceeds matrix dimensions")
        rng = np.random.default_rng(seed)
        w_real = rng.normal(0, 1 / np.sqrt(in_features), (out_features, in_features))
        self.w_real = w_real
        self.w_q, self.w_scale = quantize_int8(w_real)
        a_real = rng.normal(0, 0.05, (rank, in_features))
        self.a_q, self.a_scale = quantize_int8(a_real)
        self.b_q = np.zeros((out_features, rank), dtype=np.int64)
        self.b_scale = 1.0
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank

    def forward(self, x_q: np.ndarray) -> np.ndarray:
        main = x_q @ self.w_q.T
        proj = x_q @ self.a_q.T
        lora = proj @ self.b_q.T
        y_q = (main * S + lora) // (S * S)
        return np.clip(y_q, -(1 << 20), 1 << 20)

    def grads(self, x_q: np.ndarray, d_y: np.ndarray):
        """Integer gradients for B and A given upstream gradient d_y
        (scale S). Returns (d_b, d_a) on the S-grid."""
        proj = x_q @ self.a_q.T
        d_b = (d_y.T @ proj) // (S * S)
        d_a = ((d_y @ self.b_q).T @ x_q) // (S * S)
        return d_b, d_a

    def apply_update(self, d_b: np.ndarray, d_a: np.ndarray, lr_num: int, lr_den: int):
        """Gradient-descent step with rational learning rate (multiply +
        floor-divide only, matching circuit semantics) and int8 saturation."""
        self.b_q = np.clip(self.b_q - (d_b * lr_num) // lr_den, INT8_MIN, INT8_MAX)
        self.a_q = np.clip(self.a_q - (d_a * lr_num) // lr_den, INT8_MIN, INT8_MAX)

    def update_norm_sq(self, d_b: np.ndarray, d_a: np.ndarray) -> int:
        """Exact integer squared L2 norm of the update direction.

        The circuit proves ||step||^2 <= tau^2 with this same big-int
        inner product, avoiding an in-circuit square root.
        """
        db = d_b.astype(object)
        da = d_a.astype(object)
        return int((db * db).sum() + (da * da).sum())
