"""Poseidon2 reference tests: frozen-vector parity, sponge semantics, Merkle path."""

from __future__ import annotations

import json
from pathlib import Path

from biozk.poseidon2 import (
    ALPHA,
    P,
    T,
    hash_pair,
    leaf_hash,
    merkle_proof_field,
    merkle_root_field,
    permute,
    verify_merkle_proof_field,
)

_VECTORS = (
    Path(__file__).resolve().parent.parent
    / "circuits"
    / "biozk-circuits"
    / "vectors"
    / "vectors.json"
)


def _c1() -> dict:
    return json.loads(_VECTORS.read_text())["c1_provenance"]


def test_permutation_matches_frozen_vectors():
    for pv in _c1()["permutations"]:
        state_in = [int(x) for x in pv["state_in"]]
        expected = [int(x) for x in pv["state_out"]]
        assert permute(state_in) == expected, pv["name"]


def test_permute_is_field_reduction_and_fixed_point_free():
    out = permute([P - 1, P - 2, P - 3, P - 4, P - 5])
    assert all(0 <= x < P for x in out)
    assert len(set(out)) == T


def test_leaf_hash_matches_frozen_vector():
    m = _c1()["merkle"]
    leaf = leaf_hash(m["site_f"], m["block_index"], m["elements"])
    assert leaf == int(m["leaf"])


def test_leaf_sponge_domain_separation():
    a = leaf_hash(1, 0, [5, 6, 7, 8])
    b = leaf_hash(2, 0, [5, 6, 7, 8])
    c = leaf_hash(1, 1, [5, 6, 7, 8])
    assert len({a, b, c}) == 3


def test_hash_pair_is_node_tagged():
    assert hash_pair(3, 4) != permute([3, 4, 0, 0, 0])[0]
    assert hash_pair(3, 4) == permute([2, 3, 4, 0, 0])[0]


def test_merkle_root_and_proof_roundtrip():
    m = _c1()["merkle"]
    leaves = [int(x) for x in m["all_leaves"]]
    root = int(m["root"])
    assert merkle_root_field(leaves) == root
    for index in range(len(leaves)):
        siblings, bits = merkle_proof_field(leaves, index)
        assert verify_merkle_proof_field(leaves[index], siblings, bits, root)


def test_merkle_tamper_rejection():
    m = _c1()["merkle"]
    leaf = int(m["leaf"])
    siblings = [int(x) for x in m["siblings"]]
    bits = m["bits"]
    root = int(m["root"])
    assert verify_merkle_proof_field(leaf, siblings, bits, root)
    assert not verify_merkle_proof_field(leaf + 1, siblings, bits, root)
    assert not verify_merkle_proof_field(leaf, [siblings[0] + 1] + siblings[1:], bits, root)
    flipped = [1 - b for b in bits]
    assert not verify_merkle_proof_field(leaf, siblings, flipped, root)
