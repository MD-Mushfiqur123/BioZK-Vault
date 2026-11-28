import pytest

from biozk.packing import encode_sequence
from biozk.provenance import (
    CohortManifest,
    build_provenance,
    generate_signing_key,
    merkle_root,
    verify_block_inclusion,
)


def test_merkle_tamper_detection():
    import random

    rng = random.Random(3)
    seqs = ["".join(rng.choice("ACGT") for _ in range(200)) for _ in range(8)]
    blocks = [encode_sequence(s) for s in seqs]
    priv, pub = generate_signing_key()
    bundle, proofs = build_provenance("site-A", blocks, priv)

    for i in range(8):
        assert verify_block_inclusion(bundle, blocks[i], i, proofs[i])

    tampered = list(blocks[3])
    tampered[0] = (tampered[0] + 1) % (1 << 254)
    assert not verify_block_inclusion(bundle, tampered, 3, proofs[3])


def test_manifest_signature():
    priv, pub = generate_signing_key()
    manifest = CohortManifest(
        site_id="site-A", block_hashes=[b"\x00" * 32], consent_root=b"\x01" * 32
    )
    assert not manifest.verify(pub)
    manifest.sign(priv)
    assert manifest.verify(pub)

    priv2, pub2 = generate_signing_key()
    assert not manifest.verify(pub2)


def test_wrong_site_id_rejected():
    priv, pub = generate_signing_key()
    blocks = [encode_sequence("ACGT" * 40)]
    bundle, proofs = build_provenance("site-A", blocks, priv)
    assert verify_block_inclusion(bundle, blocks[0], 0, proofs[0])

    bundle.site_id = "site-B"
    assert not bundle.verify(pub)


def test_unsigned_bundle_rejected():
    priv, pub = generate_signing_key()
    blocks = [encode_sequence("ACGT" * 10)]
    bundle, _ = build_provenance("site-A", blocks, priv)
    bundle.manifest.signature = None
    assert not bundle.verify(pub)
