import numpy as np
import pytest

from biozk.qlora import INT8_MAX, S, QuantizedLoRALinear, quantize_int8


def test_quantization_roundtrip_scale():
    x = np.array([[0.5, -1.2], [3.0, 0.0]])
    x_q, scale = quantize_int8(x)
    recovered = x_q * scale
    assert np.max(np.abs(recovered - x)) < scale + 1e-9
    assert np.max(np.abs(x_q)) <= INT8_MAX


def test_lora_forward_shapes_and_integers():
    model = QuantizedLoRALinear(in_features=32, out_features=16, rank=4, seed=0)
    x_q = np.random.default_rng(1).integers(-64, 64, size=(8, 32))
    out = model.forward(x_q)
    assert out.shape == (8, 16)
    assert np.all(np.equal(np.mod(out, 1), 0))


def test_lora_training_reduces_loss():
    rng = np.random.default_rng(42)
    in_features, out_features, batch = 32, 16, 64
    model = QuantizedLoRALinear(in_features, out_features, rank=4, seed=1)
    x_q = rng.integers(-64, 64, size=(batch, in_features), dtype=np.int64)

    teacher_b = rng.normal(0, 0.02, (out_features, 4))
    teacher_a = rng.normal(0, 0.02, (4, in_features))
    y_real = x_q @ model.w_real.T / S + x_q @ (teacher_b @ teacher_a).T
    y_q = np.round(y_real * S).astype(np.int64)

    def loss():
        out = model.forward(x_q)
        return float(np.mean((out - y_q) ** 2))

    initial = loss()
    for _ in range(30):
        out = model.forward(x_q)
        d_b, d_a = model.grads(x_q, out - y_q)
        model.apply_update(d_b, d_a, lr_num=1, lr_den=8)
    final = loss()
    assert final < initial * 0.9, (initial, final)


def test_norm_sq_matches_direct_computation():
    model = QuantizedLoRALinear(16, 8, rank=2, seed=5)
    x_q = np.ones((4, 16), dtype=np.int64)
    d_y = np.full((4, 8), 3, dtype=np.int64)
    d_b, d_a = model.grads(x_q, d_y)
    expected = int((d_b.astype(object) ** 2).sum() + (d_a.astype(object) ** 2).sum())
    assert model.update_norm_sq(d_b, d_a) == expected


def test_rank_validation():
    with pytest.raises(ValueError):
        QuantizedLoRALinear(8, 4, rank=8, seed=0)


def test_global_scale_constant():
    assert S == 256
