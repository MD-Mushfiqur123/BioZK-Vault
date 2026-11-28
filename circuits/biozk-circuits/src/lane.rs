//! C0: 2-bit lane decomposition circuit for packed DNA field elements.
//!
//! Semantics match `biozk.packing.encode_sequence`: a chunk of at most 126
//! bases is packed most-significant-lane-first into one field element. For
//! each public packed element e the circuit proves:
//!   1. e = sum_{r=0}^{125} d_r * 4^r with every lane d_r in {0,1,2,3}
//!      (4-row lookup table), and
//!   2. the final carry is zero — exactly the strict bound
//!      e < 4^126 = 2^252 < p, the no-wrap invariant of the packing.
//!
//! The d_r witness cells are the extracted lanes consumed downstream
//! (k-mer LUT, model-input binding).

use halo2_proofs::{
    arithmetic::Field,
    circuit::{AssignedCell, Layouter, Region, SimpleFloorPlanner, Value},
    plonk::{Advice, Circuit, Column, ConstraintSystem, Error, Expression, Instance, Selector, TableColumn},
    poly::Rotation,
};

use crate::{f, F};

pub const LANES: usize = 126;
pub const REGION_ROWS: usize = LANES + 1;

#[derive(Clone, Debug, PartialEq)]
pub struct LaneConfig {
    pub elem: Column<Advice>,
    pub digit: Column<Advice>,
    pub pub_elem: Column<Instance>,
    pub s_chain: Selector,
    pub s_zero: Selector,
    pub t4: TableColumn,
}

impl LaneConfig {
    pub fn configure(meta: &mut ConstraintSystem<F>) -> Self {
        let elem = meta.advice_column();
        let digit = meta.advice_column();
        let pub_elem = meta.instance_column();
        let s_chain = meta.selector();
        let s_zero = meta.selector();
        let t4 = meta.lookup_table_column();

        meta.enable_equality(elem);
        meta.enable_equality(pub_elem);

        meta.create_gate("lane-chain", |meta| {
            let s = meta.query_selector(s_chain);
            let e = meta.query_advice(elem, Rotation::cur());
            let e_next = meta.query_advice(elem, Rotation::next());
            let d = meta.query_advice(digit, Rotation::cur());
            vec![s * (e - e_next * Expression::Constant(f(4)) - d)]
        });

        meta.create_gate("lane-closure", |meta| {
            let s = meta.query_selector(s_zero);
            let e = meta.query_advice(elem, Rotation::cur());
            vec![s * e]
        });

        meta.lookup(|meta| {
            let d = meta.query_advice(digit, Rotation::cur());
            vec![(d, t4)]
        });

        Self { elem, digit, pub_elem, s_chain, s_zero, t4 }
    }

    pub fn load_tables(&self, layouter: &mut impl Layouter<F>) -> Result<(), Error> {
        layouter.assign_table(|| "lane-lookup-table", |mut table| {
            for i in 0..4u64 {
                table.assign_cell(|| "t4", self.t4, i as usize, || Value::known(f(i)))?;
            }
            Ok(())
        })
    }
}

#[derive(Clone)]
pub struct LaneCircuit {
    pub elements: Vec<F>,
    pub digits: Vec<Vec<u64>>,
}

pub fn chain_carry(value: F, digits: &[u64]) -> Vec<F> {
    let inv4 = f(4).invert().unwrap();
    let mut chain = Vec::with_capacity(LANES + 1);
    chain.push(value);
    for r in 0..LANES {
        let next = (chain[r] - f(digits[r])) * inv4;
        chain.push(next);
    }
    chain
}

impl Circuit<F> for LaneCircuit {
    type Config = LaneConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            elements: vec![F::ZERO; self.elements.len()],
            digits: vec![vec![0u64; LANES]; self.elements.len()],
        }
    }

    fn configure(meta: &mut ConstraintSystem<F>) -> Self::Config {
        LaneConfig::configure(meta)
    }

    fn synthesize(&self, config: Self::Config, mut layouter: impl Layouter<F>) -> Result<(), Error> {
        config.load_tables(&mut layouter)?;
        for (i, value) in self.elements.iter().enumerate() {
            let digits = &self.digits[i];
            assert_eq!(digits.len(), LANES, "each element needs exactly {LANES} lanes");
            let chain = chain_carry(*value, digits);


            let first_cell: AssignedCell<F, F> = layouter.assign_region(
                || "packed-element",
                |mut region: Region<'_, F>| {
                    for r in 0..LANES {
                        config.s_chain.enable(&mut region, r)?;
                        region.assign_advice(|| "elem", config.elem, r, || Value::known(chain[r]))?;
                        region.assign_advice(|| "digit", config.digit, r, || Value::known(f(digits[r])))?;
                    }
                    config.s_zero.enable(&mut region, LANES)?;
                    region.assign_advice(|| "zero", config.elem, LANES, || Value::known(F::ZERO))?;
                    region.assign_advice(|| "elem0", config.elem, 0, || Value::known(chain[0]))
                },
            )?;
            layouter.constrain_instance(first_cell.cell(), config.pub_elem, i)?;
        }
        Ok(())
    }
}
