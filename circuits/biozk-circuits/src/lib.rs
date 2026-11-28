//! Halo2 circuits for BioZK-Vault.
//!
//! Every circuit reproduces, integer-exactly, the semantics of the Python
//! reference in `biozk/` (Stage 1). Cross-check vectors exported by
//! `tools/export_vectors.py` live in `vectors/vectors.json` and are consumed
//! by the integration tests.
//!
//! Implemented here (see docs/CIRCUIT_SPEC.md for the full spec):
//! - `lane`:  C0 — 2-bit lane decomposition of packed DNA field elements
//!            with a 4-row lookup and the strict bound element < 4^126.
//! - `norm`:  C3 — squared-L2 norm bound via 16-bit limb decomposition and
//!            limb lookups, matching `biozk.qlora.update_norm_sq`.
//! - `divclip`: C2 gadgets — floor division by a constant (quotient +
//!            remainder with range-checked remainder, Python `//` semantics)
//!            and symmetric clipping to [-H, H].
//! - `step`:  C2 — tiny composed quantized-LoRA training step (forward,
//!            integer gradients, floor divisions, clipping, norm bound).
//!
//! The working curve is Pallas/Vesta (zcash halo2 via crates.io); all gadgets
//! are field-agnostic and only rely on the scalar field exceeding 2^252, so
//! swapping to the BN254 backend (privacy-scaling-explorations halo2 fork +
//! halo2curves, needed for the future on-chain verifier) is a backend change,
//! not a circuit redesign.

pub mod arena;
pub mod c1;
pub mod divclip;
pub mod lane;
pub mod norm;
pub mod poseidon2;
pub mod folding;
pub mod gpu;
pub mod proofs;
pub mod step;

use pasta_curves::pallas;

pub type F = pallas::Scalar;

pub fn f(x: u64) -> F {
    F::from(x)
}

pub fn decimal_to_f(s: &str) -> F {
    use halo2_proofs::arithmetic::Field;
    assert!(!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()), "bad decimal: {s}");
    let mut acc = F::ZERO;
    let ten = f(10);
    for b in s.bytes() {
        acc = acc * ten + f((b - b'0') as u64);
    }
    acc
}

pub fn signed_to_f(v: i64) -> F {
    if v < 0 {
        -f((-v) as u64)
    } else {
        f(v as u64)
    }
}

pub fn f_u128(x: u128) -> F {
    use ff::PrimeField as _;
    F::from_u128(x)
}

pub fn bool_expr(e: halo2_proofs::plonk::Expression<F>) -> halo2_proofs::plonk::Expression<F> {
    let e2 = e.clone();
    let e3 = e.clone();
    e * e2 - e3
}
