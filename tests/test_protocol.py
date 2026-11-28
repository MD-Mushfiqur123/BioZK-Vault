import numpy as np
import pytest

from biozk.packing import encode_sequence
from biozk.provenance import build_provenance, generate_signing_key
from biozk.protocol import Client, Aggregator, pairwise_mask
from biozk.qlora import QuantizedLoRALinear, quantize_int8


def make_site(site_id: str, seed: int, n_blocks: int = 4):
    rng = np.random.default_rng(seed)
    blocks = []
    for i in range(n_blocks):
        seq = "".join(rng.choice(list("ACGT"), size=300))
        blocks.append(encode_sequence(seq))
    x_q = rng.integers(-64, 64, size=(32, 16), dtype=np.int64)
    y_q = rng.integers(-32, 32, size=(32, 8), dtype=np.int64)
    return blocks, x_q, y_q


def test_pairwise_masks_cancel():
    shape = (4, 4)
    seeds = {s: s.encode() for s in ["site-A", "site-B", "site-C"]}
    total = np.zeros(shape, dtype=object)
    ids = sorted(seeds)
    for a in ids:
        for b in ids:
            if a != b:
                total += pairwise_mask(seeds[a], seeds[b], shape)
    assert not total.any()


def test_honest_client_accepted_and_aggregation_exact():
    priv, pub = generate_signing_key()
    model = QuantizedLoRALinear(16, 8, rank=4, seed=11)
    clients = []
    seeds = {}
    for i, site in enumerate(["site-A", "site-B", "site-C"]):
        blocks, x_q, y_q = make_site(site, seed=100 + i)
        bundle, proofs = build_provenance(site, blocks, priv)
        clients.append(Client(site, blocks, x_q, y_q, bundle, proofs, site.encode()))
        seeds[site] = site.encode()

    updates = []
    for c in clients:
        u = c.compute_update(model, steps=3, lr_num=1, lr_den=8)
        assert u is not None, c.rejected_reason
        updates.append(u)

    agg = Aggregator(pub)
    for u in updates:
        assert agg.review(u)
    assert not agg.rejected

    total_b, total_a = agg.aggregate(seeds, model.b_q.shape, model.a_q.shape)

    expected_b = sum((u.masked_delta_b.astype(object)) for u in updates)
    expected_a = sum((u.masked_delta_a.astype(object)) for u in updates)
    assert np.array_equal(total_b, expected_b)
    assert np.array_equal(total_a, expected_a)


def test_poisoned_norm_burst_client_rejected():
    priv, pub = generate_signing_key()
    model = QuantizedLoRALinear(16, 8, rank=4, seed=11)
    blocks, x_q, y_q = make_site("site-X", seed=999)
    bundle, proofs = build_provenance("site-X", blocks, priv)

    client = Client("site-X", blocks, x_q * 10_000, y_q * 10_000, bundle, proofs, b"site-X")
    update = client.compute_update(model, steps=1, lr_num=1, lr_den=1, tau_sq=1 << 20)
    assert update is None
    assert "norm bound violated" in client.rejected_reason


def test_forged_provenance_rejected():
    priv, pub = generate_signing_key()
    priv_forged, _ = generate_signing_key()
    blocks, x_q, y_q = make_site("site-A", seed=5)
    bundle, proofs = build_provenance("site-A", blocks, priv_forged)
    model = QuantizedLoRALinear(16, 8, rank=4, seed=11)
    client = Client("site-A", blocks, x_q, y_q, bundle, proofs, b"site-A")
    update = client.compute_update(model, steps=1, lr_num=1, lr_den=8)
    agg = Aggregator(pub)
    assert not agg.review(update)
    assert agg.rejected[0][1] == "manifest signature invalid"
