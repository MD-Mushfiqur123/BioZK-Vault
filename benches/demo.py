"""End-to-end demo: 3 ancestry silos, provenance-gated masked aggregation.

Simulates the Stage-1 reference protocol on synthetic pan-ancestry silos:
signed cohort manifests, Merkle-bound genome blocks, integer-exact LoRA
updates with norm gating, pairwise-masked aggregation, and rejection of a
forged-provenance and a norm-burst client.
"""

import time

import numpy as np

from biozk.packing import BASES_PER_ELEMENT, encode_sequence, tokenize_kmers
from biozk.provenance import build_provenance, generate_signing_key, verify_block_inclusion
from biozk.protocol import Aggregator, Client, pairwise_mask
from biozk.qlora import QuantizedLoRALinear, S

SITES = ["EUR-silo", "EAS-silo", "AFR-silo"]


def make_blocks(seed: int, n_blocks: int = 8, bases_per_block: int = 100_000):
    rng = np.random.default_rng(seed)
    blocks = []
    for _ in range(n_blocks):
        seq = "".join(rng.choice(list("ACGT"), size=bases_per_block))
        blocks.append(encode_sequence(seq))
    return blocks


def main():
    print("=== BioZK-Vault Stage-1 Reference Demo ===\n")
    priv, pub = generate_signing_key()

    t0 = time.perf_counter()
    model = QuantizedLoRALinear(in_features=64, out_features=32, rank=8, seed=11)
    clients, seeds = [], {}
    for i, site in enumerate(SITES):
        blocks = make_blocks(seed=1000 + i)
        bundle, proofs = build_provenance(site, blocks, priv)
        assert verify_block_inclusion(bundle, blocks[0], 0, proofs[0])
        rng = np.random.default_rng(5000 + i)
        x_q = rng.integers(-64, 64, size=(256, 64), dtype=np.int64)
        y_q = rng.integers(-32, 32, size=(256, 32), dtype=np.int64)
        clients.append(Client(site, blocks, x_q, y_q, bundle, proofs, site.encode()))
        seeds[site] = site.encode()
    print(f"[setup] 3 silos x 8 blocks x {100_000} bases packed into "
          f"{len(make_blocks(1)[0])} field elements/block ({BASES_PER_ELEMENT} bases each)")
    print(f"[setup] provenance signed + inclusion spot-checked in "
          f"{time.perf_counter() - t0:.3f}s\n")

    t1 = time.perf_counter()
    updates = []
    for c in clients:
        u = c.compute_update(model, steps=5, lr_num=1, lr_den=16)
        assert u is not None, c.rejected_reason
        updates.append(u)
    print(f"[train ] 5 bounded SGD steps per silo in {time.perf_counter() - t1:.3f}s")

    agg = Aggregator(pub)
    for u in updates:
        assert agg.review(u)
    total_b, total_a = agg.aggregate(seeds, model.b_q.shape, model.a_q.shape)
    plain_b = sum(u.masked_delta_b.astype(object) for u in updates)
    assert np.array_equal(total_b, plain_b)
    print(f"[agg   ] masked aggregate == plaintext sum: OK "
          f"({time.perf_counter() - t1:.3f}s total)\n")

    print("=== Adversarial cases ===")
    forged_priv, _ = generate_signing_key()
    bad_blocks = make_blocks(seed=42)
    bundle_f, proofs_f = build_provenance("FORGED-silo", bad_blocks, forged_priv)
    rng = np.random.default_rng(7)
    c_bad = Client(
        "FORGED-silo", bad_blocks,
        rng.integers(-64, 64, size=(256, 64), dtype=np.int64),
        rng.integers(-32, 32, size=(256, 32), dtype=np.int64),
        bundle_f, proofs_f, b"FORGED-silo",
    )
    u_bad = c_bad.compute_update(model, steps=1, lr_num=1, lr_den=16)
    assert not agg.review(u_bad)
    print(f"[attack] forged manifest        -> rejected: {agg.rejected[-1][1]}")

    c_burst = Client(
        "AFR-silo", clients[2].blocks,
        clients[2].x_q * 50_000, clients[2].y_q * 50_000,
        clients[2].provenance, clients[2].inclusion_proofs, b"AFR-silo",
    )
    u_burst = c_burst.compute_update(model, steps=1, lr_num=1, lr_den=1, tau_sq=1 << 30)
    assert u_burst is None
    print(f"[attack] norm-burst update      -> rejected: {c_burst.rejected_reason}")

    print("\nAll integrity gates hold. Stage-2 replaces steps (signature,")
    print("inclusion, norm bound) with one folded zk-SNARK (CIRCUIT_SPEC.md).")


if __name__ == "__main__":
    main()
