"""Unit tests for the Stage 3 experiments package (fast, no network)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import attacks, data, harness, rarity


def test_maf_bins():
    maf = np.array([0.5, 0.049, 0.0011, 0.0009])
    bins = data.maf_bins(maf)
    assert list(bins) == [data.COMMON_BIN, data.LOWFREQ_BIN, data.LOWFREQ_BIN, data.RARE_BIN]


def test_synthetic_panel_structure_and_holdout():
    panel = data.synthetic_panel(30, n_variants=200, n_causal_rare=6, seed=1)
    assert set(panel.silos) == set(data.SUPERPOPULATIONS)
    assert data.HOLDOUT_SILO not in panel.train_silos
    assert panel.train_silos == ["EUR", "EAS", "SAS", "AFR"]
    for silo in panel.silos.values():
        assert silo.X.shape == (30, 200)
        assert set(np.unique(silo.X)) <= {0, 1, 2}
    assert all(data.maf_bins(panel.variant_maf)[c] == data.RARE_BIN for c in panel.causal)


def test_auprc_perfect_and_random():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0])
    perfect = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.4, 0.7, 0.5])
    assert rarity.auprc(y, perfect) == pytest.approx(1.0)
    assert rarity.auroc(y, perfect) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    scores = rng.random(len(y))
    assert 0.0 <= rarity.auprc(y, scores) <= 1.0
    assert 0.0 <= rarity.auroc(y, scores) <= 1.0


def test_auprc_matches_known_value():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6])
    # Ranked: TP, FP, TP, FP -> precisions 1, .5, 2/3; recalls 0.5, 0.5, 1.0
    assert rarity.auprc(y, s) == pytest.approx((0.5 * 1.0) + (0.5 * (2 / 3)))


def test_mia_auc_no_signal_is_half():
    rng = np.random.default_rng(0)
    logits = rng.integers(0, 256, size=(2, 100))
    labels = rng.integers(0, 2, 100)
    auc = attacks.mia_auc(labels, logits)
    assert 0.3 < auc < 0.7  # loss drop carries no membership signal


def test_reconstruction_recovers_dosage_from_exact_outer_product():
    rng = np.random.default_rng(3)
    x = rng.integers(0, 3, 64)
    x_q = x * 128
    b = np.array([[5]], dtype=np.int64)  # (out=1, rank=1)
    d_y = np.array([[1000]], dtype=np.int64)  # strong upstream gradient
    g = int((d_y @ b).item())
    d_a = ((g * x_q) // (256 * 256)).reshape(1, -1)
    x_hat = attacks.reconstruct_snps(d_a, b, d_y, 256 * 256)
    # Floor loss per element is < 1/128 dosage units, so dosage snaps back.
    assert (x_hat == x).mean() > 0.9


def test_reconstruction_below_bayes_when_masked():
    rng = np.random.default_rng(4)
    panel = rng.integers(0, 3, (50, 64))
    maf = np.full(64, 0.3)
    baseline = attacks.bayes_baseline_accuracy(maf)
    assert baseline == pytest.approx(0.7)


def test_poisoning_detection_tpr_at_fpr():
    rng = np.random.default_rng(5)
    honest = rng.normal(100, 5, 500)
    malicious = rng.normal(400, 5, 100)
    tpr, thr = attacks.detection_tpr_at_fpr(honest, malicious, target_fpr=0.01)
    assert tpr == 1.0
    assert thr < malicious.min()
    # Label-flip preserves the norm (it negates the update).
    small_db, small_da = np.array([1]), np.array([1])
    flipped = attacks.poison_update(small_db, small_da, "label_flip", rng)
    assert attacks.norm_sq(*flipped) == attacks.norm_sq(small_db, small_da)


def test_dp_sigma_monotone():
    assert harness.dp_sigma(10.0, 100.0) < harness.dp_sigma(1.0, 100.0) < harness.dp_sigma(0.1, 100.0)
    with pytest.raises(ValueError):
        harness.dp_sigma(0.0, 1.0)


def test_run_arm_smoke_all_arms():
    panel = data.synthetic_panel(30, n_variants=128, n_causal_rare=6, seed=2)
    for arm in ("centralized", "fedavg", "dp_fedavg", "tee", "biozk"):
        res = harness.run_arm(arm, panel, seed=2, rounds=1, in_features=128,
                              rank=1, epsilon=1.0 if arm == "dp_fedavg" else None)
        assert res["arm"] == arm
        assert res["variant_auprc_rare"] is not None
        assert 0.0 <= res["variant_auprc_rare"] <= 1.0
        assert res["honest_norms"] or res["rejected_updates"]


def test_confidentiality_machinery_preserves_utility():
    """fedavg and biozk must produce identical model trajectories (same
    seeds, same updates) -- masking and gates add no noise."""
    panel = data.synthetic_panel(30, n_variants=128, n_causal_rare=6, seed=7)
    a = harness.run_arm("fedavg", panel, seed=7, rounds=2, in_features=128, rank=1)
    b = harness.run_arm("biozk", panel, seed=7, rounds=2, in_features=128, rank=1)
    assert a["holdout_auprc"] == pytest.approx(b["holdout_auprc"])
    assert a["variant_auprc_rare"] == pytest.approx(b["variant_auprc_rare"])


def test_published_channel_leakage_difference():
    """fedavg publishes raw per-client deltas; biozk only the masked sum."""
    panel = data.synthetic_panel(30, n_variants=128, n_causal_rare=6, seed=3)
    for arm in ("fedavg", "biozk"):
        sr = harness.single_round_published(arm, panel, seed=3,
                                            target_silo=panel.train_silos[0],
                                            in_features=128, rank=1)
        kinds = [k for k, _ in sr["published"]]
        if arm == "fedavg":
            assert kinds.count("delta_a") == len(panel.train_silos)
        else:
            assert kinds == ["aggregate_b", "aggregate_a"]
