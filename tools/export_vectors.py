"""Export integer-exact test vectors from the Python reference implementation.

These vectors are consumed by the Halo2 circuits crate
(circuits/biozk-circuits) to prove that circuit semantics == executed
semantics. Every big integer is serialized as a decimal string.

Run from the repository root:
    PYTHONPATH=. python tools/export_vectors.py
"""

from __future__ import annotations

import json
import secrets
from pathlib import Path

import numpy as np

from biozk.poseidon2 import (
    hash_pair,
    leaf_hash,
    merkle_proof_field,
    merkle_root_field,
    permute,
    verify_merkle_proof_field,
)
from biozk.qlora import S, QuantizedLoRALinear
from biozk.packing import BASES_PER_ELEMENT, BN254_P, decode_sequence, encode_sequence

TAU_SQ = 1 << 40
VEC_DIR = Path(__file__).resolve().parents[1] / "circuits" / "biozk-circuits" / "vectors"


def dec(x) -> str:
    return str(int(x))


def digits_lsb(value: int, n_lanes: int) -> list[int]:
    return [(value >> (2 * i)) & 0b11 for i in range(n_lanes)]


def limbs16(value: int, n_limbs: int) -> list[str]:
    return [dec((value >> (16 * i)) & 0xFFFF) for i in range(n_limbs)]


def export_c0() -> list[dict]:
    rng = np.random.default_rng(2973)
    cases = []
    for name, seq in [
        ("full_252", "ACGT" * 63),
        ("all_c_126", "C" * 126),
        ("random_100", "".join(rng.choice(list("ACGT"), size=100))),
        ("random_251", "".join(rng.choice(list("ACGT"), size=251))),
        ("single", "T"),
        ("random_126", "".join(rng.choice(list("ACGT"), size=126))),
    ]:
        elements = encode_sequence(seq)
        cases.append(
            {
                "name": name,
                "seq": seq,
                "elements": [dec(e) for e in elements],
                "digits_lsb": [digits_lsb(e, BASES_PER_ELEMENT) for e in elements],
                "roundtrip_ok": decode_sequence(elements, len(seq)) == seq,
            }
        )
    return cases


def export_c2() -> list[dict]:
    cases = []
    d_in, out_f, rank, batch = 4, 3, 2, 2
    for name, seed, inject_b in [("step1_bzero", 11, False), ("step2_bnonzero", 11, True)]:
        model = QuantizedLoRALinear(d_in, out_f, rank, seed)
        rng = np.random.default_rng(seed + 1)
        x = rng.integers(-120, 121, size=(batch, d_in)).astype(np.int64)
        d_y = rng.integers(-8, 9, size=(batch, out_f)).astype(np.int64)
        if inject_b:
            model.b_q = rng.integers(-40, 41, size=(out_f, rank)).astype(np.int64)

        main = x @ model.w_q.T
        proj = x @ model.a_q.T
        lora = proj @ model.b_q.T
        num = main * S + lora
        q_fwd = num // (S * S)
        r_fwd = num - q_fwd * (S * S)
        y = np.clip(q_fwd, -(1 << 20), 1 << 20)

        db_raw = d_y.T @ proj
        db_q = db_raw // (S * S)
        db_r = db_raw - db_q * (S * S)
        da_tmp = d_y @ model.b_q
        da_raw = da_tmp.T @ x
        da_q = da_raw // (S * S)
        da_r = da_raw - da_q * (S * S)

        lr_num, lr_den = 1, 1
        b2 = np.clip(model.b_q - (db_q * lr_num) // lr_den, -127, 127)
        a2 = np.clip(model.a_q - (da_q * lr_num) // lr_den, -127, 127)
        norm_sq = int((db_q.astype(object) ** 2).sum() + (da_q.astype(object) ** 2).sum())

        cases.append(
            {
                "name": name,
                "d_in": d_in,
                "out_features": out_f,
                "rank": rank,
                "batch": batch,
                "w_q": model.w_q.tolist(),
                "a_q": model.a_q.tolist(),
                "b_q": model.b_q.tolist(),
                "x": x.tolist(),
                "d_y": d_y.tolist(),
                "main": main.tolist(),
                "proj": proj.tolist(),
                "lora": lora.tolist(),
                "num": num.tolist(),
                "q_fwd": q_fwd.tolist(),
                "r_fwd": r_fwd.tolist(),
                "y": y.tolist(),
                "db_raw": db_raw.tolist(),
                "db_q": db_q.tolist(),
                "db_r": db_r.tolist(),
                "da_tmp": da_tmp.tolist(),
                "da_raw": da_raw.tolist(),
                "da_q": da_q.tolist(),
                "da_r": da_r.tolist(),
                "lr_num": lr_num,
                "lr_den": lr_den,
                "b2": b2.tolist(),
                "a2": a2.tolist(),
                "norm_sq": dec(norm_sq),
                "limbs": limbs16(norm_sq, 3),
            }
        )
    return cases


def export_c3() -> list[dict]:
    rng = np.random.default_rng(4242)
    cases = []
    for name, shape, lo, hi, expect_valid in [
        ("honest_6", (6,), -1 << 10, 1 << 10, True),
        ("honest_14", (14,), -1 << 10, 1 << 10, True),
        ("near_boundary", (14,), -(1 << 19), 1 << 19, False),
        ("exact_tau", (1,), 1 << 20, (1 << 20) + 1, False),
        ("just_below_tau", (1,), (1 << 20) - 1, 1 << 20, True),
        ("burst", (14,), -(1 << 20), 1 << 20, False),
    ]:
        deltas = rng.integers(lo, hi, size=shape).astype(np.int64)
        norm_sq = int((deltas.astype(object) ** 2).sum())
        valid = norm_sq < TAU_SQ
        assert valid == expect_valid, (name, norm_sq)
        cases.append(
            {
                "name": name,
                "deltas": deltas.tolist(),
                "norm_sq": dec(norm_sq),
                "limbs": limbs16(norm_sq, 3),
                "expect_valid": expect_valid,
            }
        )
    return cases


def export_c1() -> dict:
    """Poseidon2 permutation vectors + a field-Merkle inclusion case."""
    rng = np.random.default_rng(991)
    perms = []
    for name in ("zero", "ones", "mixed"):
        if name == "zero":
            state = [0] * 5
        elif name == "ones":
            state = [1] * 5
        else:
            state = [int(x) for x in rng.integers(0, 1 << 32, 5)]
        perms.append({"name": name, "state_in": [dec(x) for x in state],
                      "state_out": [dec(x) for x in permute(state)]})

    site_f = 7
    target = 5
    rng_leaf = np.random.default_rng(7)
    all_elements = [int(x) for x in rng_leaf.integers(1, 1 << 16, 32)]
    leaves = [leaf_hash(site_f, i, all_elements[4 * i:4 * i + 4]) for i in range(8)]
    root = merkle_root_field(leaves)
    elements = all_elements[4 * target:4 * target + 4]
    siblings, bits = merkle_proof_field(leaves, target)
    assert verify_merkle_proof_field(leaves[target], siblings, bits, root)
    return {
        "permutations": perms,
        "merkle": {
            "site_f": site_f,
            "elements": elements,
            "block_index": target,
            "leaf": dec(leaves[target]),
            "siblings": [dec(s) for s in siblings],
            "bits": bits,
            "root": dec(root),
            "all_leaves": [dec(x) for x in leaves],
        },
    }


def main() -> None:
    VEC_DIR.mkdir(parents=True, exist_ok=True)
    doc = {
        "meta": {
            "bn254_p": dec(BN254_P),
            "s": S,
            "tau_sq": dec(TAU_SQ),
            "bases_per_element": BASES_PER_ELEMENT,
        },
        "c0_packing": export_c0(),
        "c2_step": export_c2(),
        "c3_norm": export_c3(),
        "c1_provenance": export_c1(),
    }
    out = VEC_DIR / "vectors.json"
    out.write_text(json.dumps(doc, indent=1))
    import shutil

    shutil.copyfile(Path(__file__).resolve().parents[1] / "biozk" / "poseidon2_params.json",
                    VEC_DIR / "poseidon2_params.json")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    print(f"c0 cases: {len(doc['c0_packing'])}, c2: {len(doc['c2_step'])}, "
          f"c3: {len(doc['c3_norm'])}, c1: {len(doc['c1_provenance']['permutations'])} perms + merkle")


if __name__ == "__main__":
    main()
