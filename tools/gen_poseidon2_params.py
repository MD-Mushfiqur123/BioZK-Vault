#!/usr/bin/env python3
"""Deterministic Poseidon2 parameter generation for the C1 provenance circuit.

Round constants are derived with a transparent, reproducible procedure
(Nothing-up-my-sleeve): a SHA-256 counter stream per round constant,
rejection-sampled into [1, p). Both the Python reference (biozk.poseidon2)
and the Rust circuit (biozk-circuits/src/poseidon2.rs) read the same
frozen JSON, so parity is exact by construction.

Parameters (Poseidon2 paper, BN254-family, alpha=5, 128-bit security):
    width t = 5 (rate 4, capacity 1), R_F = 8, R_P = 60
    M_E = circ(2, 1, 1, 1, 1)          (external linear layer)
    M_I = diag(d) + all-ones           (internal linear layer)

NOTE (documented deviation, docs/CIRCUIT_SPEC.md C1): the canonical
HorizenLabs BN254 constants target t=3; we derive transparent constants
for our t=5 instantiation instead. Swapping constant files is a
data-only change.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

# pallas::Scalar modulus (scalar field of Pallas / base field of Vesta),
# read back from the Rust crate as -F::ONE + 1 via ff 0.13; a BN254-class
# 2^254 prime family member. Verified against the crate, not assumed:
# 0x40000000000000000000000000000000224698fc0994a8dd8c46eb2100000001
P = 28948022309329048855892746252171976963363056481941647379679742748393362948097

T = 5
ALPHA = 5
R_F = 8
R_P = 60

# Internal-matrix diagonal (Poseidon2 paper's t=5 recommendation), M_I = diag + J.
M_INT_DIAG = [5, 15, 17, 12, 16]

STREAM_PREFIX = b"biozk-poseidon2-const-v1"


def _constant(tag: str, index: int) -> int:
    """Rejection-sampled constant from a SHA-256 counter stream."""
    counter = 0
    while True:
        blob = hashlib.sha256(
            STREAM_PREFIX + tag.encode() + index.to_bytes(4, "big") + counter.to_bytes(4, "big")
        ).digest()
        value = int.from_bytes(blob, "big")
        if 0 < value < P:
            return value
        counter += 1


def generate() -> dict:
    if pow(2, P - 1, P) != 1:
        raise RuntimeError("modulus sanity check failed")
    m_ext = [[2 if i == j else 1 for j in range(T)] for i in range(T)]

    # Security check: M_I must be invertible over F_p (Gaussian elimination
    # on integers, exact since entries are tiny).
    mat = [[(1 + (M_INT_DIAG[i] if i == j else 0)) for j in range(T)] for i in range(T)]
    for col in range(T):
        piv = next(r for r in range(col, T) if mat[r][col] % P)
        mat[col], mat[piv] = mat[piv], mat[col]
        inv = pow(mat[col][col], P - 2, P)
        mat[col] = [(v * inv) % P for v in mat[col]]
        for r in range(T):
            if r != col and mat[r][col] % P:
                f = mat[r][col]
                mat[r] = [(mat[r][c] - f * mat[col][c]) % P for c in range(T)]
    for r in range(T):
        if mat[r][r] != 1:
            raise RuntimeError("internal matrix singular")

    # All field constants are emitted as decimal strings (same convention as
    # vectors.json) so JSON parsers never lose precision on 254-bit values.
    params = {
        "p": str(P),
        "t": T,
        "alpha": ALPHA,
        "r_f": R_F,
        "r_p": R_P,
        "m_ext": [[str(v) for v in row] for row in m_ext],
        "m_int_diag": [str(v) for v in M_INT_DIAG],
        "first_full_rc": [[str(_constant("first_full", r * T + i)) for i in range(T)] for r in range(R_F // 2)],
        "partial_rc": [str(_constant("partial", r)) for r in range(R_P)],
        "second_full_rc": [[str(_constant("second_full", r * T + i)) for i in range(T)] for r in range(R_F // 2)],
    }
    return params


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("biozk/poseidon2_params.json")
    params = generate()
    out_path.write_text(json.dumps(params, indent=1))
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes): "
          f"t={T} alpha={ALPHA} R_F={R_F} R_P={R_P}")


if __name__ == "__main__":
    main()
