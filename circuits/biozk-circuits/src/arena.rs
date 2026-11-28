//! A tiny single-column constraint arena used by the C2 gadgets and the
//! composed training-step circuit.
//!
//! Every scalar variable occupies one row of one advice column. Constraints
//! are linear combinations plus degree-2 product terms anchored at a row;
//! all references are rotations within the same column. One gated lookup
//! provides 8-bit range checks; 16-bit range checks decompose the variable
//! into two base-256 limbs, each range-checked over the 8-bit table.
//!
//! The plan is deterministic per shape, so `configure` rebuilds it via the
//! `PlanProvider` trait and emits real gate expressions for every constraint.

use std::marker::PhantomData;

use halo2_proofs::{
    arithmetic::Field,
    circuit::{Layouter, Region, SimpleFloorPlanner, Value},
    plonk::{Advice, Circuit, Column, ConstraintSystem, Error, Expression, Instance, Selector, TableColumn, VirtualCells},
    poly::Rotation,
};

use crate::{f, f_u128, signed_to_f, F};

#[derive(Clone, Debug)]
pub enum Cons {
    /// sum(coeff * var) + const = 0
    Lin { anchor: usize, terms: Vec<(i64, usize)>, const_term: i128 },
    /// sum(prod_coeff * a * b) + sum(coeff * var) + const = 0
    QuadSum { anchor: usize, prods: Vec<(i64, usize, usize)>, terms: Vec<(i64, usize)>, const_term: i128 },
}

impl Cons {
    pub fn anchor(&self) -> usize {
        match self {
            Cons::Lin { anchor, .. } | Cons::QuadSum { anchor, .. } => *anchor,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ArenaPlan {
    pub names: Vec<String>,
    pub cons: Vec<Cons>,
    pub r8_rows: Vec<usize>,
    pub inst_vars: Vec<usize>,
    pub zero: usize,
    /// (parent, lo_child, hi_child) for every 16-bit value decomposed into
    /// base-256 limbs; `synthesize` derives the limb witnesses from the
    /// parent's i64 value.
    pub derived: Vec<(usize, usize, usize)>,
    next_anchor: usize,
}

impl ArenaPlan {
    pub fn new() -> Self {
        let mut plan = Self::default();
        plan.zero = plan.push("zero");
        plan
    }

    pub fn push(&mut self, name: &str) -> usize {
        self.names.push(name.to_string());
        self.names.len() - 1
    }

    /// Every constraint gets its own anchor row. With the previous
    /// max-var-row anchoring, hundreds of selectors activated on the same
    /// late rows, and halo2's selector compression could not pack them,
    /// blowing up the number of committed fixed columns (and real-prover
    /// memory) — MockProver hid this. Distinct anchors keep activations
    /// row-disjoint so the selectors compress into a handful of columns.
    fn next_anchor(&mut self) -> usize {
        let a = self.next_anchor;
        self.next_anchor += 1;
        a
    }

    pub fn push_const(&mut self, name: &str, value: i64) -> usize {
        let v = self.push(name);
        let anchor = self.next_anchor();
        self.cons.push(Cons::Lin { anchor, terms: vec![(1, v)], const_term: -(value as i128) });
        v
    }

    pub fn lin(&mut self, terms: Vec<(i64, usize)>, const_term: i128) {
        let anchor = self.next_anchor();
        self.cons.push(Cons::Lin { anchor, terms, const_term });
    }

    pub fn quad(&mut self, prods: Vec<(i64, usize, usize)>, terms: Vec<(i64, usize)>, const_term: i128) {
        let anchor = self.next_anchor();
        self.cons.push(Cons::QuadSum { anchor, prods, terms, const_term });
    }

    /// 16-bit range check via base-256 limb decomposition. A dedicated
    /// 65536-row table would force k >= 17 and, with hundreds of
    /// constraints, blow past available memory in the real prover (each
    /// constraint's evaluation is materialized as an 8n-cell polynomial).
    /// Two 8-bit lookups keep the table at 256 rows.
    pub fn range16(&mut self, var: usize) {
        let name = self.names[var].clone();
        let lo = self.push(&format!("{name}.lo"));
        let hi = self.push(&format!("{name}.hi"));
        self.lin(vec![(1, var), (-1, lo), (-256, hi)], 0);
        self.range8(lo);
        self.range8(hi);
        self.derived.push((var, lo, hi));
    }

    pub fn range8(&mut self, var: usize) {
        self.r8_rows.push(var);
    }

    pub fn bind_instance(&mut self, var: usize) {
        self.inst_vars.push(var);
    }
}

pub trait PlanProvider {
    fn build_plan() -> ArenaPlan;
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArenaConfig {
    v: Column<Advice>,
    inst: Column<Instance>,
    _t8: TableColumn,
    s_cons: Vec<Selector>,
    q8: Column<Advice>,
    s_req8: Selector,
}

fn var_expr(meta: &mut VirtualCells<'_, F>, v: Column<Advice>, anchor: usize, var: usize) -> Expression<F> {
    meta.query_advice(v, Rotation(var as i32 - anchor as i32))
}

impl ArenaConfig {
    fn configure_with_plan(meta: &mut ConstraintSystem<F>, plan: &ArenaPlan) -> Self {
        let v = meta.advice_column();
        let inst = meta.instance_column();
        let t8 = meta.lookup_table_column();
        let s_cons: Vec<Selector> = (0..plan.cons.len()).map(|_| meta.selector()).collect();
        let q8 = meta.advice_column();
        let s_req8 = meta.selector();

        meta.enable_equality(v);
        meta.enable_equality(inst);

        meta.create_gate("arena-req8-gate", |meta| {
            let req8 = meta.query_selector(s_req8);
            let q8 = meta.query_advice(q8, Rotation::cur());
            vec![req8 * (q8 - Expression::Constant(F::ONE))]
        });

        for (k, cons) in plan.cons.iter().enumerate() {
            let sel = s_cons[k];
            let anchor = cons.anchor();
            meta.create_gate("arena-cons", move |meta| {
                let s = meta.query_selector(sel);
                let expr = match cons {
                    Cons::Lin { terms, const_term, .. } => {
                        let mut e = Expression::Constant(F::ZERO);
                        for (c, var) in terms {
                            e = e + Expression::Constant(field_i64(*c)) * var_expr(meta, v, anchor, *var);
                        }
                        e + Expression::Constant(field_i128(*const_term))
                    }
                    Cons::QuadSum { prods, terms, const_term, .. } => {
                        let mut e = Expression::Constant(F::ZERO);
                        for (pc, a, b) in prods {
                            e = e
                                + Expression::Constant(field_i64(*pc))
                                    * var_expr(meta, v, anchor, *a)
                                    * var_expr(meta, v, anchor, *b);
                        }
                        for (c, var) in terms {
                            e = e + Expression::Constant(field_i64(*c)) * var_expr(meta, v, anchor, *var);
                        }
                        e + Expression::Constant(field_i128(*const_term))
                    }
                };
                vec![s * expr]
            });
        }

        meta.lookup(|meta| {
            let q = meta.query_advice(q8, Rotation::cur());
            let x = meta.query_advice(v, Rotation::cur());
            vec![(q * x, t8)]
        });

        Self { v, inst, _t8: t8, s_cons, q8, s_req8 }
    }

    fn load_tables(&self, layouter: &mut impl Layouter<F>) -> Result<(), Error> {
        layouter.assign_table(|| "t8", |mut table| {
            for i in 0..(1u64 << 8) {
                table.assign_cell(|| "v", self._t8, i as usize, || Value::known(f(i)))?;
            }
            Ok(())
        })
    }
}

pub fn field_i64(x: i64) -> F {
    if x < 0 {
        -f((-x) as u64)
    } else {
        f(x as u64)
    }
}

pub fn field_i128(x: i128) -> F {
    if x < 0 {
        -f_u128((-x) as u128)
    } else {
        f_u128(x as u128)
    }
}

pub struct ArenaCircuit<P: PlanProvider> {
    pub witness: Vec<i64>,
    _provider: PhantomData<P>,
}

impl<P: PlanProvider> ArenaCircuit<P> {
    pub fn new(witness: Vec<i64>) -> Self {
        Self { witness, _provider: PhantomData }
    }
}

impl<P: PlanProvider> Circuit<F> for ArenaCircuit<P> {
    type Config = ArenaConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self::new(vec![0i64; self.witness.len()])
    }

    fn configure(meta: &mut ConstraintSystem<F>) -> Self::Config {
        let plan = P::build_plan();
        ArenaConfig::configure_with_plan(meta, &plan)
    }

    fn synthesize(&self, config: Self::Config, mut layouter: impl Layouter<F>) -> Result<(), Error> {
        config.load_tables(&mut layouter)?;
        let plan = P::build_plan();
        let n = plan.names.len();
        let mut vals: Vec<i64> = vec![0i64; n];
        for (i, w) in self.witness.iter().take(n).enumerate() {
            if i != plan.zero {
                vals[i] = *w;
            }
        }
        for &(parent, lo, hi) in plan.derived.iter() {
            let w = vals[parent];
            vals[lo] = w & 0xFF;
            vals[hi] = (w >> 8) & 0xFF;
        }
        let mut witness: Vec<Value<F>> = vals.iter().map(|&w| Value::known(signed_to_f(w))).collect();
        witness[plan.zero] = Value::known(F::ZERO);

        layouter.assign_region(
            || "arena",
            |mut region: Region<'_, F>| {
                let mut cells = Vec::with_capacity(n);
                for (i, w) in witness.iter().enumerate() {
                    cells.push(region.assign_advice(|| "v", config.v, i, || *w)?);
                }
                for (k, cons) in plan.cons.iter().enumerate() {
                    config.s_cons[k].enable(&mut region, cons.anchor())?;
                }
                for &r in plan.r8_rows.iter() {
                    region.assign_advice(|| "q8", config.q8, r, || Value::known(F::ONE))?;
                    config.s_req8.enable(&mut region, r)?;
                }
                for (offset, &var) in plan.inst_vars.iter().enumerate() {
                    let pub_cell = region.assign_advice_from_instance(
                        || "pub",
                        config.inst,
                        offset,
                        config.v,
                        n + offset,
                    )?;
                    region.constrain_equal(cells[var].cell(), pub_cell.cell())?;
                }
                Ok(())
            },
        )?;
        Ok(())
    }
}
