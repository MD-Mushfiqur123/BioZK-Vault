//! Poseidon2 over the pallas scalar field (software reference for the
//! C1 provenance circuit).
//!
//! Reads the same frozen parameter file as the Python reference
//! (`biozk/poseidon2_params.json`, copied into `vectors/` by
//! `tools/export_vectors.py`), so parity is exact by construction:
//!
//!     t = 5 (rate 4, capacity 1), alpha = 5, R_F = 8, R_P = 60
//!     M_E = circ(2, 1, 1, 1, 1);  M_I = diag + all-ones
//!
//! Round structure (Poseidon2 paper): initial M_E, R_F/2 full rounds
//! (rc, s-box everywhere, M_E), R_P partial rounds (rc[0], s-box on
//! state[0], M_I), R_F/2 full rounds.

use halo2_proofs::arithmetic::Field;

use crate::{decimal_to_f, f, F};
use serde_json::Value;

pub struct Poseidon2Params {
    pub t: usize,
    pub alpha: u64,
    pub m_ext: Vec<Vec<F>>,
    pub m_int_diag: Vec<F>,
    pub first_full_rc: Vec<Vec<F>>,
    pub partial_rc: Vec<F>,
    pub second_full_rc: Vec<Vec<F>>,
}

pub const PARAMS_JSON: &str = include_str!("../vectors/poseidon2_params.json");

pub fn load_params() -> Poseidon2Params {
    let doc: Value = serde_json::from_str(PARAMS_JSON).expect("poseidon2_params.json parses");
    let mat = |m: &Value| -> Vec<Vec<F>> {
        m.as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| decimal_to_f(x.as_str().unwrap()))
                    .collect()
            })
            .collect()
    };
    let vec_f = |v: &Value| -> Vec<F> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| decimal_to_f(x.as_str().unwrap()))
            .collect()
    };
    Poseidon2Params {
        t: doc["t"].as_u64().unwrap() as usize,
        alpha: doc["alpha"].as_u64().unwrap(),
        m_ext: mat(&doc["m_ext"]),
        m_int_diag: vec_f(&doc["m_int_diag"]),
        first_full_rc: (0..doc["first_full_rc"].as_array().unwrap().len())
            .map(|r| vec_f(&doc["first_full_rc"][r]))
            .collect(),
        partial_rc: vec_f(&doc["partial_rc"]),
        second_full_rc: (0..doc["second_full_rc"].as_array().unwrap().len())
            .map(|r| vec_f(&doc["second_full_rc"][r]))
            .collect(),
    }
}

impl Poseidon2Params {
    fn mat_ext(&self, state: &[F]) -> Vec<F> {
        (0..self.t)
            .map(|i| {
                state
                    .iter()
                    .enumerate()
                    .map(|(j, &s)| self.m_ext[i][j] * s)
                    .sum()
            })
            .collect()
    }

    fn mat_int(&self, state: &[F]) -> Vec<F> {
        let total: F = state.iter().copied().sum();
        (0..self.t)
            .map(|i| total + self.m_int_diag[i] * state[i])
            .collect()
    }

    fn sbox(&self, x: F) -> F {
        let x2 = x * x;
        let x4 = x2 * x2;
        x4 * x
    }

    /// Full round-by-round trace: entry 0 is the state after the initial
    /// external mixing, entry r + 1 is the state after round r. The last
    /// entry equals `permute`.
    pub fn permute_trace(&self, state: &[F]) -> Vec<[F; 5]> {
        assert_eq!(state.len(), self.t);
        let mut s = [state[0], state[1], state[2], state[3], state[4]];
        let mixed = self.mat_ext(&s);
        s.copy_from_slice(&mixed);
        let total_rounds =
            self.first_full_rc.len() + self.partial_rc.len() + self.second_full_rc.len();
        let mut trace = Vec::with_capacity(1 + total_rounds);
        trace.push(s);
        for r in 0..self.first_full_rc.len() {
            for i in 0..self.t {
                s[i] = s[i] + self.first_full_rc[r][i];
            }
            for i in 0..self.t {
                s[i] = self.sbox(s[i]);
            }
            let e = self.mat_ext(&s);
            s.copy_from_slice(&e);
            trace.push(s);
        }
        for r in 0..self.partial_rc.len() {
            s[0] = s[0] + self.partial_rc[r];
            s[0] = self.sbox(s[0]);
            let e = self.mat_int(&s);
            s.copy_from_slice(&e);
            trace.push(s);
        }
        for r in 0..self.second_full_rc.len() {
            for i in 0..self.t {
                s[i] = s[i] + self.second_full_rc[r][i];
            }
            for i in 0..self.t {
                s[i] = self.sbox(s[i]);
            }
            let e = self.mat_ext(&s);
            s.copy_from_slice(&e);
            trace.push(s);
        }
        trace
    }

    pub fn permute(&self, state: &[F]) -> Vec<F> {
        self.permute_trace(state).last().expect("non-empty").to_vec()
    }

    /// Software mirror of `biozk.poseidon2.leaf_hash`: rate-4 sponge with
    /// LEAF_TAG as capacity prefix, absorbing [site, index, e0, e1] then
    /// [site, index, e2, e3], squeezing state[0].
    pub fn leaf_hash(&self, site_f: F, block_index: F, elements: &[u64]) -> F {
        assert_eq!(elements.len(), 4, "leaf sponge expects 4 packed elements");
        let absorb = |state: &[F; 5], pad: [F; 4]| -> [F; 5] {
            let inp = [
                state[0],
                state[1] + pad[0],
                state[2] + pad[1],
                state[3] + pad[2],
                state[4] + pad[3],
            ];
            let out = self.permute(&inp);
            [out[0], out[1], out[2], out[3], out[4]]
        };
        let s0 = [f(LEAF_TAG), F::ZERO, F::ZERO, F::ZERO, F::ZERO];
        let s1 = absorb(&s0, [site_f, block_index, f(elements[0]), f(elements[1])]);
        let s2 = absorb(&s1, [site_f, block_index, f(elements[2]), f(elements[3])]);
        s2[0]
    }

    pub fn hash_pair(&self, left: F, right: F) -> F {
        self.permute(&[f(NODE_TAG), left, right, F::ZERO, F::ZERO])[0]
    }
}

pub const LEAF_TAG: u64 = 1;
pub const NODE_TAG: u64 = 2;

