//! Sangria-style relaxed R1CS folding over pallas — the accumulator core of
//! a Nova-style IVC prover.
//!
//! A fresh instance satisfies `Az ∘ Bz = Cz` with `u = 1`, `E = 0`. Folding
//! absorbs a fresh witness `z2` into a relaxed accumulator `(u, E, z)`:
//!
//! ```text
//! z' = z + r·z2
//! u' = u + r
//! E' = E + r·T,  T = Az ∘ Bz2 + Az2 ∘ Bz − u·Cz2 − Cz
//! ```
//!
//! so the folded accumulator again satisfies
//! `(Az') ∘ (Bz') = u'·(Cz') + E'` over the SAME matrices, and an unbounded
//! chain of same-shape steps collapses into one constant-size relaxed
//! instance. The Fiat-Shamir challenge `r` is derived with the in-repo
//! Poseidon2 sponge over `(u, E, z, z2)`.
//!
//! This module is deliberately dependency-free (no external folding crate):
//! it demonstrates the exact algebra BioZK-Vault uses to fold per-genome
//! block proofs into a single accumulator before the final IPA wrapper.

use halo2_proofs::arithmetic::Field;

use crate::{f, F};
use crate::poseidon2::{load_params, NODE_TAG};

/// Row-sparse matrix: one term list per constraint row.
#[derive(Clone, Debug)]
pub struct SparseMat {
    pub n_rows: usize,
    pub n_cols: usize,
    pub rows: Vec<Vec<(usize, u64)>>,
}

impl SparseMat {
    pub fn mul(&self, z: &[F]) -> Vec<F> {
        assert_eq!(z.len(), self.n_cols, "witness length must match n_cols");
        self.rows
            .iter()
            .map(|row| {
                row.iter().fold(F::ZERO, |acc, (col, coef)| acc + f(*coef) * z[*col])
            })
            .collect()
    }
}

/// An R1CS system shared by every folded step. `z[0]` must be the constant 1.
#[derive(Clone, Debug)]
pub struct R1cs {
    pub a: SparseMat,
    pub b: SparseMat,
    pub c: SparseMat,
    pub n_vars: usize,
}

impl R1cs {
    pub fn new(
        n_vars: usize,
        a: Vec<Vec<(usize, u64)>>,
        b: Vec<Vec<(usize, u64)>>,
        c: Vec<Vec<(usize, u64)>>,
    ) -> Self {
        let n_rows = a.len();
        assert_eq!(b.len(), n_rows, "A/B row count mismatch");
        assert_eq!(c.len(), n_rows, "A/C row count mismatch");
        let mat = |rows: Vec<Vec<(usize, u64)>>| SparseMat { n_rows, n_cols: n_vars, rows };
        Self { a: mat(a), b: mat(b), c: mat(c), n_vars }
    }
}

/// Relaxed R1CS instance: witness `z`, scalar `u`, and error term `E`.
#[derive(Clone, Debug)]
pub struct RelaxedInstance {
    pub u: F,
    pub e: Vec<F>,
    pub z: Vec<F>,
}

impl RelaxedInstance {
    /// Wrap a fresh, fully satisfying witness into a relaxed accumulator.
    pub fn fresh(z: Vec<F>) -> Self {
        assert_eq!(z[0], F::ONE, "z[0] must be the R1CS constant 1");
        let n = z.len();
        Self { u: F::ONE, e: vec![F::ZERO; n], z }
    }

    pub fn is_satisfied(&self, r1cs: &R1cs) -> bool {
        let az = r1cs.a.mul(&self.z);
        let bz = r1cs.b.mul(&self.z);
        let cz = r1cs.c.mul(&self.z);
        az.iter()
            .zip(bz.iter())
            .map(|(&a, &b)| a * b)
            .zip(cz.iter().zip(self.e.iter()))
            .all(|(lhs, (&c, &e))| lhs == self.u * c + e)
    }
}

/// Sangria cross term for folding a satisfied fresh `z2` into the
/// accumulator `acc`: T = Az ∘ Bz2 + Az2 ∘ Bz − u·Cz2 − Cz.
pub fn cross_term(r1cs: &R1cs, acc: &RelaxedInstance, z2: &[F]) -> Vec<F> {
    let az = r1cs.a.mul(&acc.z);
    let bz = r1cs.b.mul(&acc.z);
    let cz = r1cs.c.mul(&acc.z);
    let az2 = r1cs.a.mul(z2);
    let bz2 = r1cs.b.mul(z2);
    let cz2 = r1cs.c.mul(z2);
    az.iter()
        .zip(bz2.iter())
        .map(|(&a, &b)| a * b)
        .zip(az2.iter().zip(bz.iter()).map(|(&a, &b)| a * b))
        .zip(cz2.iter())
        .zip(cz.iter())
        .map(|(((t1, t2), &c2), &c)| t1 + t2 - acc.u * c2 - c)
        .collect()
}

/// Deterministic Fiat-Shamir challenge from (u, E, z, z2) via the Poseidon2
/// pairwise-hash chain (NODE_TAG domain separation).
pub fn challenge(acc: &RelaxedInstance, z2: &[F]) -> F {
    let params = load_params();
    let mut h = f(NODE_TAG);
    for v in std::iter::once(acc.u)
        .chain(acc.e.iter().copied())
        .chain(acc.z.iter().copied())
        .chain(z2.iter().copied())
    {
        h = params.hash_pair(h, v);
    }
    h
}

/// Fold a fresh (u2 = 1, E2 = 0) instance into the accumulator.
pub fn fold(r1cs: &R1cs, acc: &RelaxedInstance, z2: &[F]) -> RelaxedInstance {
    assert_eq!(z2.len(), r1cs.n_vars, "fresh witness length mismatch");
    let r = challenge(acc, z2);
    let t = cross_term(r1cs, acc, z2);
    RelaxedInstance {
        u: acc.u + r,
        e: acc.e.iter().zip(t.iter()).map(|(&e, &t)| e + r * t).collect(),
        z: acc.z.iter().zip(z2.iter()).map(|(&z, &z2)| z + r * z2).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f;

    /// x_{next} = x^2 with witness z = [1, x, x_next].
    fn quadratic_r1cs() -> R1cs {
        R1cs::new(
            3,
            vec![vec![(1, 1)]],
            vec![vec![(1, 1)]],
            vec![vec![(2, 1)]],
        )
    }

    #[test]
    fn fresh_instance_and_cross_term_algebra() {
        let r1cs = quadratic_r1cs();
        let z = vec![F::ONE, f(3), f(9)];
        let acc = RelaxedInstance::fresh(z);
        assert!(acc.is_satisfied(&r1cs));

        let z2 = vec![F::ONE, f(9), f(81)];
        let t = cross_term(&r1cs, &acc, &z2);
        // For two fresh instances (u = 1): T = Az∘Bz2 + Az2∘Bz − Cz2 − Cz
        // = x·x2 + x²·x2 − x_next2 − x_next  (elementwise on the single row).
        let expected = f(3) * f(9) + f(9) * f(3) - f(81) - f(9);
        assert_eq!(t[0], expected);
    }

    #[test]
    fn ivc_quadratic_chain_folds_into_one_accumulator() {
        let r1cs = quadratic_r1cs();
        let steps = 8;
        let x0 = f(2);

        let mut acc = RelaxedInstance::fresh(vec![F::ONE, x0, x0 * x0]);
        assert!(acc.is_satisfied(&r1cs));

        let mut x = x0 * x0;
        for i in 1..steps {
            let z2 = vec![F::ONE, x, x * x];
            acc = fold(&r1cs, &acc, &z2);
            assert!(acc.is_satisfied(&r1cs), "folded accumulator must stay satisfied after step {i}");
            x = x * x;
        }
        // x accumulates 2^steps squarings: x = x0^(2^steps) = 2^256.
        assert_eq!(x, x0.pow_vartime(&[1u64 << steps]), "chain endpoint mismatch");
    }

    #[test]
    fn folding_rejects_unsatisfied_fresh_witness() {
        let r1cs = quadratic_r1cs();
        let acc = RelaxedInstance::fresh(vec![F::ONE, f(3), f(9)]);
        let bad = vec![F::ONE, f(4), f(17)];
        let folded = fold(&r1cs, &acc, &bad);
        assert!(!folded.is_satisfied(&r1cs), "folding an unsatisfied witness must poison the accumulator");
    }

    #[test]
    fn challenge_is_deterministic_and_input_bound() {
        let acc = RelaxedInstance::fresh(vec![F::ONE, f(3), f(9)]);
        let z2 = vec![F::ONE, f(9), f(81)];
        assert_eq!(challenge(&acc, &z2), challenge(&acc, &z2));
        let mut z3 = z2.clone();
        z3[2] = f(80);
        assert_ne!(challenge(&acc, &z2), challenge(&acc, &z3));
    }
}
