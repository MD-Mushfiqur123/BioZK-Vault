//! C3: bounded-update norm circuit.
//!
//! Proves sum_i d_i^2 < tau^2 with tau^2 = 2^40, exactly matching
//! `biozk.qlora.update_norm_sq` and `biozk.protocol.NORM_TAU_SQ`.
//!
//! Per delta value: signed decomposition d = (1 - 2 s) |d| with |d| split
//! into two range-checked 16-bit limbs (so |d| < 2^32), and sq = d^2.
//! A running sum accumulates the squares; the total is decomposed into
//! three 16-bit limbs with the top limb restricted to [0, 2^8), which is
//! equivalent to the strict bound total < 2^40.

use halo2_proofs::{
    circuit::{Layouter, Region, SimpleFloorPlanner, Value},
    plonk::{Advice, Circuit, Column, ConstraintSystem, Error, Expression, Selector, TableColumn},
    poly::Rotation,
};

use crate::{bool_expr, f, f_u128, signed_to_f, F};

pub const TAU_SQ: u128 = 1 << 40;

#[derive(Clone, Debug, PartialEq)]
pub struct NormConfig {
    val: Column<Advice>,
    sgn: Column<Advice>,
    abs_v: Column<Advice>,
    l0: Column<Advice>,
    l1: Column<Advice>,
    sq: Column<Advice>,
    acc: Column<Advice>,
    fl0: Column<Advice>,
    fl1: Column<Advice>,
    fl2: Column<Advice>,
    s_val: Selector,
    s_first: Selector,
    s_step: Selector,
    s_final: Selector,
    t16: TableColumn,
    t8: TableColumn,
}

impl NormConfig {
    pub fn configure(meta: &mut ConstraintSystem<F>) -> Self {
        let val = meta.advice_column();
        let sgn = meta.advice_column();
        let abs_v = meta.advice_column();
        let l0 = meta.advice_column();
        let l1 = meta.advice_column();
        let sq = meta.advice_column();
        let acc = meta.advice_column();
        let fl0 = meta.advice_column();
        let fl1 = meta.advice_column();
        let fl2 = meta.advice_column();
        let s_val = meta.selector();
        let s_first = meta.selector();
        let s_step = meta.selector();
        let s_final = meta.selector();
        let t16 = meta.lookup_table_column();
        let t8 = meta.lookup_table_column();

        meta.create_gate("norm-value", |meta| {
            let s = meta.query_selector(s_val);
            let v = meta.query_advice(val, Rotation::cur());
            let g = meta.query_advice(sgn, Rotation::cur());
            let a = meta.query_advice(abs_v, Rotation::cur());
            let l0 = meta.query_advice(l0, Rotation::cur());
            let l1 = meta.query_advice(l1, Rotation::cur());
            let q = meta.query_advice(sq, Rotation::cur());
            let two = Expression::Constant(f(2));
            let k16 = Expression::Constant(f(1u64 << 16));
            vec![
                s.clone() * bool_expr(g.clone()),
                s.clone() * (a.clone() - v.clone() + two * v.clone() * g),
                s.clone() * (a - l0 - k16 * l1),
                s * (q - v.clone() * v),
            ]
        });

        meta.create_gate("norm-acc-first", |meta| {
            let s = meta.query_selector(s_first);
            let a = meta.query_advice(acc, Rotation::cur());
            let q = meta.query_advice(sq, Rotation::cur());
            vec![s * (a - q)]
        });

        meta.create_gate("norm-acc-step", |meta| {
            let s = meta.query_selector(s_step);
            let a = meta.query_advice(acc, Rotation::cur());
            let a_prev = meta.query_advice(acc, Rotation::prev());
            let q = meta.query_advice(sq, Rotation::cur());
            vec![s * (a - a_prev - q)]
        });

        meta.create_gate("norm-final-limbs", |meta| {
            let s = meta.query_selector(s_final);
            let fl0 = meta.query_advice(fl0, Rotation::cur());
            let fl1 = meta.query_advice(fl1, Rotation::cur());
            let fl2 = meta.query_advice(fl2, Rotation::cur());
            let acc_prev = meta.query_advice(acc, Rotation::prev());
            vec![s * (fl0 + Expression::Constant(f(1u64 << 16)) * fl1 + Expression::Constant(f(1u64 << 32)) * fl2 - acc_prev)]
        });

        meta.lookup(|meta| {
            let x = meta.query_advice(l0, Rotation::cur());
            vec![(x, t16)]
        });
        meta.lookup(|meta| {
            let x = meta.query_advice(l1, Rotation::cur());
            vec![(x, t16)]
        });
        meta.lookup(|meta| {
            let x = meta.query_advice(fl0, Rotation::cur());
            vec![(x, t16)]
        });
        meta.lookup(|meta| {
            let x = meta.query_advice(fl1, Rotation::cur());
            vec![(x, t16)]
        });
        meta.lookup(|meta| {
            let x = meta.query_advice(fl2, Rotation::cur());
            vec![(x, t8)]
        });

        Self { val, sgn, abs_v, l0, l1, sq, acc, fl0, fl1, fl2, s_val, s_first, s_step, s_final, t16, t8 }
    }

    pub fn load_tables(&self, layouter: &mut impl Layouter<F>) -> Result<(), Error> {
        layouter.assign_table(|| "t16", |mut table| {
            for i in 0..(1u64 << 16) {
                table.assign_cell(|| "v", self.t16, i as usize, || Value::known(f(i)))?;
            }
            Ok(())
        })?;
        layouter.assign_table(|| "t8", |mut table| {
            for i in 0..(1u64 << 8) {
                table.assign_cell(|| "v", self.t8, i as usize, || Value::known(f(i)))?;
            }
            Ok(())
        })
    }
}

#[derive(Clone)]
pub struct NormCircuit {
    pub deltas: Vec<i64>,
}

pub fn norm_sq(deltas: &[i64]) -> i128 {
    deltas.iter().map(|d| *d as i128 * *d as i128).sum()
}

pub fn limbs(norm: i128) -> [u64; 3] {
    let n = norm as u128;
    [(n & 0xFFFF) as u64, ((n >> 16) & 0xFFFF) as u64, ((n >> 32) & 0xFFFF) as u64]
}

impl Circuit<F> for NormCircuit {
    type Config = NormConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self { deltas: vec![0i64; self.deltas.len()] }
    }

    fn configure(meta: &mut ConstraintSystem<F>) -> Self::Config {
        NormConfig::configure(meta)
    }

    fn synthesize(&self, config: Self::Config, mut layouter: impl Layouter<F>) -> Result<(), Error> {
        config.load_tables(&mut layouter)?;
        let n = self.deltas.len();
        assert!(n > 0, "norm circuit needs at least one delta");
        let total = norm_sq(&self.deltas);
        let fl = limbs(total);

        layouter.assign_region(
            || "norm-bound",
            |mut region: Region<'_, F>| {
                let mut running: i128 = 0;
                for (r, &d) in self.deltas.iter().enumerate() {
                    config.s_val.enable(&mut region, r)?;
                    let (sgn, abs) = if d < 0 { (1u64, (-d) as u64) } else { (0u64, d as u64) };
                    region.assign_advice(|| "val", config.val, r, || Value::known(signed_to_f(d)))?;
                    region.assign_advice(|| "sgn", config.sgn, r, || Value::known(f(sgn)))?;
                    region.assign_advice(|| "abs", config.abs_v, r, || Value::known(f(abs)))?;
                    region.assign_advice(|| "l0", config.l0, r, || Value::known(f(abs & 0xFFFF)))?;
                    region.assign_advice(|| "l1", config.l1, r, || Value::known(f((abs >> 16) & 0xFFFF)))?;
                    let sq128 = d as i128 * d as i128;
                    region.assign_advice(|| "sq", config.sq, r, || Value::known(f_u128(sq128 as u128)))?;
                    running += sq128;
                    region.assign_advice(|| "acc", config.acc, r, || Value::known(f_u128(running as u128)))?;
                    if r == 0 {
                        config.s_first.enable(&mut region, r)?;
                    } else {
                        config.s_step.enable(&mut region, r)?;
                    }
                }
                config.s_final.enable(&mut region, n)?;
                region.assign_advice(|| "fl0", config.fl0, n, || Value::known(f(fl[0])))?;
                region.assign_advice(|| "fl1", config.fl1, n, || Value::known(f(fl[1])))?;
                region.assign_advice(|| "fl2", config.fl2, n, || Value::known(f(fl[2])))?;
                Ok(())
            },
        )
    }
}
