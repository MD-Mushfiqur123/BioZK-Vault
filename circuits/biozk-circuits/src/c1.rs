//! C1: Poseidon2 provenance circuit — Merkle inclusion over the circuit field.
//!
//! Proves that the Poseidon2 root recomputed from a private leaf preimage
//! (site id, block index, packed-DNA field elements) and a private
//! authentication path equals the public root committed in the
//! sequencer-signed provenance manifest (docs/CIRCUIT_SPEC.md C1).
//!
//! Layout: 5 permutations (2 leaf-sponge absorbs + 3 node hashes), each
//! occupying PERM_ROWS = 1 + 68 rows — one init row holding the pre-mixing
//! permutation input plus one row per round — and one final root row whose
//! advice cell is copy-bound to the public instance value. Every round has
//! its own selector (8 full + 60 partial), with round constants and the
//! external/internal matrices embedded as `Expression::Constant` from the
//! frozen `vectors/poseidon2_params.json`, so a malicious prover cannot
//! substitute different constants per row.
//!
//! Per-row invariants (all enforced by gates):
//!   init row:    t = M_E * s, plus per-kind state bindings:
//!                  leaf absorb 1: s = [LEAF_TAG, site, idx, e0, e1]
//!                  leaf absorb 2: s_i = t_i@(-1) + pad_i   (sponge absorb)
//!                  node hash:     s = [NODE_TAG, (1-b)cur + b*sib,
//!                                      (1-b)sib + b*cur, 0, 0], b boolean
//!   round row:   s = t@(-1) (chain), t = round function of s
//!   root row:    instance_root = t_0@(-1)
//!
//! Ed25519 manifest-signature verification intentionally stays outside the
//! circuit (documented deviation): the circuit proves knowledge of the
//! preimage whose root appears in the signed manifest.

use halo2_proofs::{
    arithmetic::Field,
    circuit::{Layouter, Region, SimpleFloorPlanner, Value},
    plonk::{Advice, Circuit, Column, ConstraintSystem, Error, Expression, Instance, Selector},
    poly::Rotation,
};

use crate::poseidon2::{load_params, LEAF_TAG, NODE_TAG};
use crate::{bool_expr, f, F};

pub const PERM_ROUNDS: usize = 68;
pub const PERM_ROWS: usize = PERM_ROUNDS + 1;
pub const N_LEVELS: usize = 3;
pub const N_PERMS: usize = 2 + N_LEVELS;
pub const N_ROWS: usize = N_PERMS * PERM_ROWS + 1;

fn pow5(e: Expression<F>) -> Expression<F> {
    let e2 = e.clone() * e.clone();
    let e4 = e2.clone() * e2.clone();
    e4 * e
}

#[derive(Clone, Debug, PartialEq)]
pub struct C1Witness {
    pub site_f: u64,
    pub block_index: u64,
    pub elements: [u64; 4],
    pub bits: [u64; 3],
    pub siblings: [F; 3],
    pub inputs: Vec<[F; 5]>,
    pub traces: Vec<Vec<[F; 5]>>,
}

impl C1Witness {
    /// Recompute the full permutation trace with the software Poseidon2
    /// (biozk-circuits::poseidon2), which is vector-checked against the
    /// Python reference (`biozk.poseidon2`).
    pub fn build(
        site_f: u64,
        block_index: u64,
        elements: [u64; 4],
        siblings: [F; 3],
        bits: [u64; 3],
    ) -> Self {
        let params = load_params();
        let site = f(site_f);
        let idx = f(block_index);
        let elems = [f(elements[0]), f(elements[1]), f(elements[2]), f(elements[3])];

        let leaf_in1 = [f(LEAF_TAG), site, idx, elems[0], elems[1]];
        let out1 = params.permute(&leaf_in1);
        let leaf_in2 = [
            out1[0],
            out1[1] + site,
            out1[2] + idx,
            out1[3] + elems[2],
            out1[4] + elems[3],
        ];
        let out2 = params.permute(&leaf_in2);

        let mut inputs = vec![leaf_in1, leaf_in2];
        let mut traces = vec![params.permute_trace(&leaf_in1), params.permute_trace(&leaf_in2)];

        let mut current = out2[0];
        for l in 0..N_LEVELS {
            let sib = siblings[l];
            let (a, b) = if bits[l] == 0 { (current, sib) } else { (sib, current) };
            let inp = [f(NODE_TAG), a, b, F::ZERO, F::ZERO];
            let out = params.permute(&inp);
            traces.push(params.permute_trace(&inp));
            inputs.push(inp);
            current = out[0];
        }

        Self { site_f, block_index, elements, bits, siblings, inputs, traces }
    }

    pub fn root(&self) -> F {
        let params = load_params();
        params.permute(&self.inputs[N_PERMS - 1])[0]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct C1Config {
    s: [Column<Advice>; 5],
    t: [Column<Advice>; 5],
    p: [Column<Advice>; 4],
    bcol: Column<Advice>,
    inst: Column<Instance>,
    q_init: Selector,
    q_init_leaf: Selector,
    q_absorb: Selector,
    q_init_node: Selector,
    s_chain: Selector,
    q_full: Vec<Selector>,
    q_part: Vec<Selector>,
}

impl C1Config {
    pub fn configure(meta: &mut ConstraintSystem<F>) -> Self {
        let s: [Column<Advice>; 5] = std::array::from_fn(|_| meta.advice_column());
        let t: [Column<Advice>; 5] = std::array::from_fn(|_| meta.advice_column());
        let p: [Column<Advice>; 4] = std::array::from_fn(|_| meta.advice_column());
        let bcol = meta.advice_column();
        let inst = meta.instance_column();
        meta.enable_equality(s[0]);
        meta.enable_equality(t[0]);
        meta.enable_equality(inst);

        let q_init = meta.selector();
        let q_init_leaf = meta.selector();
        let q_absorb = meta.selector();
        let q_init_node = meta.selector();
        let s_chain = meta.selector();
        let q_full: Vec<Selector> = (0..8).map(|_| meta.selector()).collect();
        let q_part: Vec<Selector> = (0..60).map(|_| meta.selector()).collect();

        let params = load_params();

        meta.create_gate("c1-init-mix", |meta| {
            let q = meta.query_selector(q_init);
            (0..5)
                .map(|j| {
                    let tv = meta.query_advice(t[j], Rotation::cur());
                    let mut e = tv;
                    for i in 0..5 {
                        let sv = meta.query_advice(s[i], Rotation::cur());
                        e = e - Expression::Constant(params.m_ext[j][i]) * sv;
                    }
                    q.clone() * e
                })
                .collect::<Vec<_>>()
        });

        meta.create_gate("c1-init-leaf", |meta| {
            let q = meta.query_selector(q_init_leaf);
            let s0 = meta.query_advice(s[0], Rotation::cur());
            let mut cons = vec![q.clone() * (s0 - Expression::Constant(f(LEAF_TAG)))];
            for j in 0..4 {
                let sv = meta.query_advice(s[j + 1], Rotation::cur());
                let pv = meta.query_advice(p[j], Rotation::cur());
                cons.push(q.clone() * (sv - pv));
            }
            cons
        });

        meta.create_gate("c1-absorb", |meta| {
            let q = meta.query_selector(q_absorb);
            let mut cons = Vec::new();
            for j in 0..5 {
                let sv = meta.query_advice(s[j], Rotation::cur());
                let tp = meta.query_advice(t[j], Rotation::prev());
                let mut e = sv - tp;
                if j > 0 {
                    let pv = meta.query_advice(p[j - 1], Rotation::cur());
                    e = e - pv;
                }
                cons.push(q.clone() * e);
            }
            cons
        });

        meta.create_gate("c1-init-node", |meta| {
            let q = meta.query_selector(q_init_node);
            let s0 = meta.query_advice(s[0], Rotation::cur());
            let s1 = meta.query_advice(s[1], Rotation::cur());
            let s2 = meta.query_advice(s[2], Rotation::cur());
            let s3 = meta.query_advice(s[3], Rotation::cur());
            let s4 = meta.query_advice(s[4], Rotation::cur());
            let b = meta.query_advice(bcol, Rotation::cur());
            let cur = meta.query_advice(t[0], Rotation::prev());
            let sib = meta.query_advice(p[0], Rotation::cur());
            let one = Expression::Constant(f(1));
            vec![
                q.clone() * (s0 - Expression::Constant(f(NODE_TAG))),
                q.clone() * bool_expr(b.clone()),
                q.clone() * (s1 - (one.clone() - b.clone()) * cur.clone() - b.clone() * sib.clone()),
                q.clone() * (s2 - sib.clone() - b.clone() * (cur.clone() - sib)),
                q.clone() * s3,
                q * s4,
            ]
        });

        meta.create_gate("c1-chain", |meta| {
            let q = meta.query_selector(s_chain);
            (0..5)
                .map(|j| {
                    let sv = meta.query_advice(s[j], Rotation::cur());
                    let tp = meta.query_advice(t[j], Rotation::prev());
                    q.clone() * (sv - tp)
                })
                .collect::<Vec<_>>()
        });

        for r in 0..8 {
            let rcs: &[F] =
                if r < 4 { &params.first_full_rc[r] } else { &params.second_full_rc[r - 4] };
            meta.create_gate("c1-full-round", |meta| {
                let q = meta.query_selector(q_full[r]);
                (0..5)
                    .map(|j| {
                        let tv = meta.query_advice(t[j], Rotation::cur());
                        let mut e = tv;
                        for i in 0..5 {
                            let sv = meta.query_advice(s[i], Rotation::cur());
                            let x = sv + Expression::Constant(rcs[i]);
                            e = e - Expression::Constant(params.m_ext[j][i]) * pow5(x);
                        }
                        q.clone() * e
                    })
                    .collect::<Vec<_>>()
            });
        }

        for r in 0..60 {
            let rc = params.partial_rc[r];
            let d: Vec<F> = params.m_int_diag.clone();
            meta.create_gate("c1-part-round", |meta| {
                let q = meta.query_selector(q_part[r]);
                let x0 = pow5(meta.query_advice(s[0], Rotation::cur()) + Expression::Constant(rc));
                let mut base = Expression::Constant(F::ZERO);
                for i in 1..5 {
                    base = base + meta.query_advice(s[i], Rotation::cur());
                }
                let mut cons = Vec::new();
                let t0 = meta.query_advice(t[0], Rotation::cur());
                let c0 = d[0] + f(1);
                cons.push(q.clone() * (t0 - base.clone() - Expression::Constant(c0) * x0.clone()));
                for j in 1..5 {
                    let tj = meta.query_advice(t[j], Rotation::cur());
                    let sj = meta.query_advice(s[j], Rotation::cur());
                    cons.push(
                        q.clone()
                            * (tj - base.clone() - x0.clone() - Expression::Constant(d[j]) * sj),
                    );
                }
                cons
            });
        }

        Self { s, t, p, bcol, inst, q_init, q_init_leaf, q_absorb, q_init_node, s_chain, q_full, q_part }
    }
}

#[derive(Clone)]
pub struct C1Circuit {
    pub witness: C1Witness,
}

impl C1Witness {
    fn zeroed_like(&self) -> Self {
        Self {
            site_f: 0,
            block_index: 0,
            elements: [0; 4],
            bits: [0; 3],
            siblings: [F::ZERO; 3],
            inputs: self.inputs.iter().map(|_| [F::ZERO; 5]).collect(),
            traces: self.traces.iter().map(|tr| vec![[F::ZERO; 5]; tr.len()]).collect(),
        }
    }
}

impl Circuit<F> for C1Circuit {
    type Config = C1Config;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self { witness: self.witness.zeroed_like() }
    }

    fn configure(meta: &mut ConstraintSystem<F>) -> Self::Config {
        C1Config::configure(meta)
    }

    fn synthesize(&self, config: Self::Config, mut layouter: impl Layouter<F>) -> Result<(), Error> {
        let w = &self.witness;
        assert_eq!(w.inputs.len(), N_PERMS, "witness must contain {} permutations", N_PERMS);
        layouter.assign_region(
            || "c1-provenance",
            |mut region: Region<'_, F>| {
                let mut last_t0 = None;
                for k in 0..N_PERMS {
                    let base = k * PERM_ROWS;
                    config.q_init.enable(&mut region, base)?;
                    for j in 0..5 {
                        region.assign_advice(
                            || "s-init",
                            config.s[j],
                            base,
                            || Value::known(w.inputs[k][j]),
                        )?;
                        region.assign_advice(
                            || "t-init",
                            config.t[j],
                            base,
                            || Value::known(w.traces[k][0][j]),
                        )?;
                    }
                    match k {
                        0 => {
                            config.q_init_leaf.enable(&mut region, base)?;
                            let pads = [w.site_f, w.block_index, w.elements[0], w.elements[1]];
                            for (j, &p) in pads.iter().enumerate() {
                                region.assign_advice(
                                    || "pad",
                                    config.p[j],
                                    base,
                                    || Value::known(f(p)),
                                )?;
                            }
                        }
                        1 => {
                            config.q_absorb.enable(&mut region, base)?;
                            let pads = [w.site_f, w.block_index, w.elements[2], w.elements[3]];
                            for (j, &p) in pads.iter().enumerate() {
                                region.assign_advice(
                                    || "pad",
                                    config.p[j],
                                    base,
                                    || Value::known(f(p)),
                                )?;
                            }
                        }
                        _ => {
                            config.q_init_node.enable(&mut region, base)?;
                            let l = k - 2;
                            region.assign_advice(
                                || "sibling",
                                config.p[0],
                                base,
                                || Value::known(w.siblings[l]),
                            )?;
                            for j in 1..4 {
                                region.assign_advice(
                                    || "pad-zero",
                                    config.p[j],
                                    base,
                                    || Value::known(F::ZERO),
                                )?;
                            }
                            region.assign_advice(
                                || "bit",
                                config.bcol,
                                base,
                                || Value::known(f(w.bits[l])),
                            )?;
                        }
                    }
                    for r in 0..PERM_ROUNDS {
                        let row = base + 1 + r;
                        config.s_chain.enable(&mut region, row)?;
                        for j in 0..5 {
                            region.assign_advice(
                                || "s-round",
                                config.s[j],
                                row,
                                || Value::known(w.traces[k][r][j]),
                            )?;
                            let cell = region.assign_advice(
                                || "t-round",
                                config.t[j],
                                row,
                                || Value::known(w.traces[k][r + 1][j]),
                            )?;
                            if k == N_PERMS - 1 && r == PERM_ROUNDS - 1 && j == 0 {
                                last_t0 = Some(cell);
                            }
                        }
                        if r < 4 {
                            config.q_full[r].enable(&mut region, row)?;
                        } else if r < 4 + 60 {
                            config.q_part[r - 4].enable(&mut region, row)?;
                        } else {
                            config.q_full[4 + (r - 64)].enable(&mut region, row)?;
                        }
                    }
                }
                let root_cell = region.assign_advice_from_instance(
                    || "pub-root",
                    config.inst,
                    0,
                    config.s[0],
                    N_ROWS - 1,
                )?;
                region.constrain_equal(last_t0.expect("final t0 assigned").cell(), root_cell.cell())?;
                Ok(())
            },
        )
    }
}
