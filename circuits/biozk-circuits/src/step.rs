//! C2: tiny composed quantized-LoRA training step.
//!
//! Reproduces one full bounded-SGD step of `biozk.qlora.QuantizedLoRALinear`
//! inside a single circuit, integer-exactly:
//!   main  = x @ W^T                    (scale S^2)
//!   proj  = x @ A^T                    (scale S^2)
//!   lora  = proj @ B^T                 (scale S^3)
//!   num   = main * S + lora
//!   y     = clip(num // S^2, -2^20, 2^20)
//!   d_b   = (d_y^T proj) // S^2        (scale S)
//!   d_a   = ((d_y B)^T x) // S^2       (scale S)
//!   b2    = clip(B - d_b, -127, 127)   (rational lr fixed to 1/1)
//!   a2    = clip(A - d_a, -127, 127)
//!   ||d_b||^2 + ||d_a||^2 < 2^40      (C3 norm bound)
//!
//! Shapes are compile-time constants (small reference dimensions); the
//! production circuit is the same composition at deployment shapes.

use std::marker::PhantomData;

use halo2_proofs::plonk::ConstraintSystem;

use crate::arena::{ArenaCircuit, ArenaPlan, PlanProvider};
use crate::divclip::{clip_witness, push_clip, push_floordiv};

pub const D_IN: usize = 4;
pub const OUT_F: usize = 3;
pub const RANK: usize = 2;
pub const BATCH: usize = 2;

pub const S: i64 = 1 << 8;
pub const S2: i64 = 1 << 16;
pub const H_FWD: i64 = 1 << 20;
pub const H_UPD: i64 = 127;

/// Row-index bookkeeping for the composed circuit.
#[derive(Clone, Debug)]
pub struct StepLayout {
    pub plan: ArenaPlan,
    pub x: Vec<Vec<usize>>,
    pub d_y: Vec<Vec<usize>>,
    pub w: Vec<Vec<usize>>,
    pub a: Vec<Vec<usize>>,
    pub b: Vec<Vec<usize>>,
    pub main: Vec<Vec<usize>>,
    pub proj: Vec<Vec<usize>>,
    pub lora: Vec<Vec<usize>>,
    pub num: Vec<Vec<usize>>,
    pub y: Vec<Vec<usize>>,
    pub dbr: Vec<Vec<usize>>,
    pub dbq: Vec<Vec<usize>>,
    pub dat: Vec<Vec<usize>>,
    pub dar: Vec<Vec<usize>>,
    pub daq: Vec<Vec<usize>>,
    pub b2: Vec<Vec<usize>>,
    pub a2: Vec<Vec<usize>>,
    pub acc: Vec<usize>,
    pub fl: [usize; 3],
}

fn grid(plan: &mut ArenaPlan, prefix: &str, rows: usize, cols: usize) -> Vec<Vec<usize>> {
    (0..rows)
        .map(|r| (0..cols).map(|c| plan.push(&format!("{prefix}.{r}.{c}"))).collect())
        .collect()
}

pub fn build_layout() -> StepLayout {
    let mut plan = ArenaPlan::new();

    let x = grid(&mut plan, "x", BATCH, D_IN);
    let d_y = grid(&mut plan, "dy", BATCH, OUT_F);
    let w = grid(&mut plan, "w", OUT_F, D_IN);
    let a = grid(&mut plan, "a", RANK, D_IN);
    let b = grid(&mut plan, "b", OUT_F, RANK);
    let main = grid(&mut plan, "main", BATCH, OUT_F);
    let proj = grid(&mut plan, "proj", BATCH, RANK);
    let lora = grid(&mut plan, "lora", BATCH, OUT_F);
    let num = grid(&mut plan, "num", BATCH, OUT_F);
    let y = grid(&mut plan, "y", BATCH, OUT_F);
    let dbr = grid(&mut plan, "dbr", OUT_F, RANK);
    let dbq = grid(&mut plan, "dbq", OUT_F, RANK);
    let dat = grid(&mut plan, "dat", BATCH, RANK);
    let dar = grid(&mut plan, "dar", RANK, D_IN);
    let daq = grid(&mut plan, "daq", RANK, D_IN);
    let b2 = grid(&mut plan, "b2", OUT_F, RANK);
    let a2 = grid(&mut plan, "a2", RANK, D_IN);

    for r in 0..BATCH {
        for j in 0..OUT_F {
            // main[r][j] = sum_i x[r][i] * w[j][i]
            let prods: Vec<(i64, usize, usize)> =
                (0..D_IN).map(|i| (1, x[r][i], w[j][i])).collect();
            plan.quad(prods, vec![(-1, main[r][j])], 0);
            // num[r][j] = main[r][j] * S + lora[r][j]
            plan.lin(vec![(1, num[r][j]), (-S, main[r][j]), (-1, lora[r][j])], 0);
        }
        for k in 0..RANK {
            // proj[r][k] = sum_i x[r][i] * a[k][i]
            let prods: Vec<(i64, usize, usize)> =
                (0..D_IN).map(|i| (1, x[r][i], a[k][i])).collect();
            plan.quad(prods, vec![(-1, proj[r][k])], 0);
            // dat[r][k] = sum_j d_y[r][j] * b[j][k]
            let prods: Vec<(i64, usize, usize)> =
                (0..OUT_F).map(|j| (1, d_y[r][j], b[j][k])).collect();
            plan.quad(prods, vec![(-1, dat[r][k])], 0);
        }
        for j in 0..OUT_F {
            // lora[r][j] = sum_k proj[r][k] * b[j][k]
            let prods: Vec<(i64, usize, usize)> =
                (0..RANK).map(|k| (1, proj[r][k], b[j][k])).collect();
            plan.quad(prods, vec![(-1, lora[r][j])], 0);
        }
    }

    for r in 0..BATCH {
        for j in 0..OUT_F {
            let q = plan.push(&format!("qf.{r}.{j}"));
            let rr = plan.push(&format!("rf.{r}.{j}"));
            // num = q * S^2 + r
            plan.lin(vec![(1, num[r][j]), (-S2, q), (-1, rr)], 0);
            plan.range16(rr);
            let c = push_clip(&mut plan, q, H_FWD as u64, &format!("clipy.{r}.{j}"));
            plan.lin(vec![(1, y[r][j]), (-1, c)], 0);
            plan.bind_instance(y[r][j]);
        }
    }

    for j in 0..OUT_F {
        for k in 0..RANK {
            // dbr[j][k] = sum_r d_y[r][j] * proj[r][k]
            let prods: Vec<(i64, usize, usize)> =
                (0..BATCH).map(|r| (1, d_y[r][j], proj[r][k])).collect();
            plan.quad(prods, vec![(-1, dbr[j][k])], 0);
            let (_q, rr) = push_floordiv(&mut plan, dbr[j][k], S2 as u64, &format!("divb.{j}.{k}"));
            plan.lin(vec![(1, dbq[j][k]), (-1, _q)], 0);
            let _ = rr;
            plan.bind_instance(dbq[j][k]);
        }
    }

    for k in 0..RANK {
        for i in 0..D_IN {
            // dar[k][i] = sum_r dat[r][k] * x[r][i]
            let prods: Vec<(i64, usize, usize)> =
                (0..BATCH).map(|r| (1, dat[r][k], x[r][i])).collect();
            plan.quad(prods, vec![(-1, dar[k][i])], 0);
            let (_q, rr) = push_floordiv(&mut plan, dar[k][i], S2 as u64, &format!("diva.{k}.{i}"));
            plan.lin(vec![(1, daq[k][i]), (-1, _q)], 0);
            let _ = rr;
            plan.bind_instance(daq[k][i]);
        }
    }

    // Update with lr = 1/1 and int8 saturation: b2 = clip(b - dbq, 127)
    for j in 0..OUT_F {
        for k in 0..RANK {
            let t = plan.push(&format!("b2t.{j}.{k}"));
            plan.lin(vec![(1, t), (-1, b[j][k]), (1, dbq[j][k])], 0);
            let c = push_clip(&mut plan, t, H_UPD as u64, &format!("clipb.{j}.{k}"));
            plan.lin(vec![(1, b2[j][k]), (-1, c)], 0);
        }
    }
    for k in 0..RANK {
        for i in 0..D_IN {
            let t = plan.push(&format!("a2t.{k}.{i}"));
            plan.lin(vec![(1, t), (-1, a[k][i]), (1, daq[k][i])], 0);
            let c = push_clip(&mut plan, t, H_UPD as u64, &format!("clipa.{k}.{i}"));
            plan.lin(vec![(1, a2[k][i]), (-1, c)], 0);
        }
    }

    // Norm bound over the update deltas (C3): sq = d^2, running sum, limbs.
    let mut sq_vars: Vec<usize> = Vec::new();
    for j in 0..OUT_F {
        for k in 0..RANK {
            let sq = plan.push(&format!("sq.b.{j}.{k}"));
            plan.quad(vec![(-1, dbq[j][k], dbq[j][k])], vec![(1, sq)], 0);
            sq_vars.push(sq);
        }
    }
    for k in 0..RANK {
        for i in 0..D_IN {
            let sq = plan.push(&format!("sq.a.{k}.{i}"));
            plan.quad(vec![(-1, daq[k][i], daq[k][i])], vec![(1, sq)], 0);
            sq_vars.push(sq);
        }
    }
    let mut acc: Vec<usize> = Vec::new();
    for (n, &sq) in sq_vars.iter().enumerate() {
        let a = plan.push(&format!("acc.{n}"));
        if n == 0 {
            plan.lin(vec![(1, a), (-1, sq)], 0);
        } else {
            plan.lin(vec![(1, a), (-1, acc[n - 1]), (-1, sq)], 0);
        }
        acc.push(a);
    }
    let fl = [
        plan.push("fl.0"),
        plan.push("fl.1"),
        plan.push("fl.2"),
    ];
    let last = *acc.last().unwrap();
    plan.lin(
        vec![(1, fl[0]), ((1 << 16), fl[1]), ((1 << 32), fl[2]), (-1, last)],
        0,
    );
    plan.range16(fl[0]);
    plan.range16(fl[1]);
    plan.range8(fl[2]);

    StepLayout { plan, x, d_y, w, a, b, main, proj, lora, num, y, dbr, dbq, dat, dar, daq, b2, a2, acc, fl }
}

pub struct StepPlanProvider;

impl PlanProvider for StepPlanProvider {
    fn build_plan() -> ArenaPlan {
        build_layout().plan
    }
}

pub type StepCircuit = ArenaCircuit<StepPlanProvider>;

pub struct StepWitness;

impl StepWitness {
    /// Full witness aligned with the plan's variable rows, derived from the
    /// Python-exported case data.
    pub fn build(
        w_q: &[Vec<i64>],
        a_q: &[Vec<i64>],
        b_q: &[Vec<i64>],
        x: &[Vec<i64>],
        d_y: &[Vec<i64>],
        main: &[Vec<i64>],
        proj: &[Vec<i64>],
        lora: &[Vec<i64>],
        num: &[Vec<i64>],
        q_fwd: &[Vec<i64>],
        r_fwd: &[Vec<i64>],
        y: &[Vec<i64>],
        db_raw: &[Vec<i64>],
        db_q: &[Vec<i64>],
        _db_r: &[Vec<i64>],
        da_tmp: &[Vec<i64>],
        da_raw: &[Vec<i64>],
        da_q: &[Vec<i64>],
        _da_r: &[Vec<i64>],
        norm_sq: i128,
    ) -> Vec<i64> {
        let layout = build_layout();
        let mut wv = vec![0i64; layout.plan.names.len()];
        let mut put = |slot: &Vec<Vec<usize>>, vals: &[Vec<i64>]| {
            for (r, row) in slot.iter().enumerate() {
                for (c, &var) in row.iter().enumerate() {
                    wv[var] = vals[r][c];
                }
            }
        };
        put(&layout.x, x);
        put(&layout.d_y, d_y);
        put(&layout.w, w_q);
        put(&layout.a, a_q);
        put(&layout.b, b_q);
        put(&layout.main, main);
        put(&layout.proj, proj);
        put(&layout.lora, lora);
        put(&layout.num, num);
        put(&layout.y, y);
        put(&layout.dbr, db_raw);
        put(&layout.dbq, db_q);
        put(&layout.dat, da_tmp);
        put(&layout.dar, da_raw);
        put(&layout.daq, da_q);
        wv[layout.fl[0]] = ((norm_sq as u128) & 0xFFFF) as i64;
        wv[layout.fl[1]] = (((norm_sq as u128) >> 16) & 0xFFFF) as i64;
        wv[layout.fl[2]] = (((norm_sq as u128) >> 32) & 0xFFFF) as i64;

        // Fill every non-leaf gadget variable by name: q/r of the forward
        // divisions, clip internals, b2t/a2t, division remainders for the
        // gradients, sq/acc chain.
        for r in 0..BATCH {
            for j in 0..OUT_F {
                let qname = format!("qf.{r}.{j}");
                let rname = format!("rf.{r}.{j}");
                let idx = layout.plan.names.iter().position(|n| *n == qname).unwrap();
                wv[idx] = q_fwd[r][j];
                let idx = layout.plan.names.iter().position(|n| *n == rname).unwrap();
                wv[idx] = r_fwd[r][j];
                fill_clip(&layout.plan.names, &mut wv, &format!("clipy.{r}.{j}"), q_fwd[r][j], H_FWD);
            }
        }
        for j in 0..OUT_F {
            for k in 0..RANK {
                fill_div(&layout.plan.names, &mut wv, &format!("divb.{j}.{k}"), db_raw[j][k], S2);
                let t = b_q[j][k] - db_q[j][k];
                let tidx = layout.plan.names.iter().position(|n| *n == format!("b2t.{j}.{k}")).unwrap();
                wv[tidx] = t;
                fill_clip(&layout.plan.names, &mut wv, &format!("clipb.{j}.{k}"), t, H_UPD);
                wv[layout.b2[j][k]] = crate::divclip::clip_sym(t, H_UPD);
            }
        }
        for k in 0..RANK {
            for i in 0..D_IN {
                fill_div(&layout.plan.names, &mut wv, &format!("diva.{k}.{i}"), da_raw[k][i], S2);
                let t = a_q[k][i] - da_q[k][i];
                let tidx = layout.plan.names.iter().position(|n| *n == format!("a2t.{k}.{i}")).unwrap();
                wv[tidx] = t;
                fill_clip(&layout.plan.names, &mut wv, &format!("clipa.{k}.{i}"), t, H_UPD);
                wv[layout.a2[k][i]] = crate::divclip::clip_sym(t, H_UPD);
            }
        }
        let mut running: i128 = 0;
        let mut sq_idx = 0usize;
        let deltas: Vec<i64> = db_q.iter().flatten().copied().chain(da_q.iter().flatten().copied()).collect();
        for &d in &deltas {
            let sq_name = if sq_idx < OUT_F * RANK {
                format!("sq.b.{}.{}", sq_idx / RANK, sq_idx % RANK)
            } else {
                let t = sq_idx - OUT_F * RANK;
                format!("sq.a.{}.{}", t / D_IN, t % D_IN)
            };
            let idx = layout.plan.names.iter().position(|n| *n == sq_name).unwrap();
            wv[idx] = (d as i128 * d as i128) as i64;
            let acc_name = format!("acc.{sq_idx}");
            let idx = layout.plan.names.iter().position(|n| *n == acc_name).unwrap();
            running += d as i128 * d as i128;
            wv[idx] = running as i64;
            sq_idx += 1;
        }
        wv
    }
}

fn fill_div(names: &[String], wv: &mut [i64], prefix: &str, x: i64, divisor: i64) {
    let (q, r) = crate::divclip::python_floor_div(x, divisor);
    for suffix in ["q", "r"] {
        let name = format!("{prefix}.{suffix}");
        let idx = names.iter().position(|n| *n == name).unwrap();
        wv[idx] = if suffix == "q" { q } else { r };
    }
}

fn fill_clip(names: &[String], wv: &mut [i64], prefix: &str, t: i64, h: i64) {
    let ws = clip_witness(t, h).expect("clip witness out of range");
    for (n, name) in ["h", "s_t", "L0", "L1", "L2", "L3", "abs", "d", "s1", "p0", "p1", "s2", "q0", "q1", "rho", "mag", "c"]
        .iter()
        .enumerate()
    {
        let full = format!("{prefix}.{name}");
        let idx = names.iter().position(|x| *x == full).unwrap();
        wv[idx] = ws[n];
    }
}

pub fn configure_shape(_meta: &mut ConstraintSystem<crate::F>) {
    let _ = PhantomData::<StepPlanProvider>;
}
