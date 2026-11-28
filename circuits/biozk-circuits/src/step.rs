//! C2: quantized-LoRA training step circuit, shape-parameterized.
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
//! The reference shape (tiny, Python-cross-checked) and production shapes
//! share one builder: `build_layout_shape`. Deployment shapes are selected
//! through the const-generic `ShapeProvider`; the native integer reference
//! `native_step` mirrors `biozk.qlora` exactly and generates witnesses at
//! any shape without Python-exported vectors.

use std::marker::PhantomData;

use halo2_proofs::plonk::ConstraintSystem;

use crate::arena::{ArenaCircuit, ArenaPlan, PlanProvider};
use crate::divclip::{clip_sym, clip_witness, python_floor_div, push_clip, push_floordiv};

pub const D_IN: usize = 4;
pub const OUT_F: usize = 3;
pub const RANK: usize = 2;
pub const BATCH: usize = 2;

pub const S: i64 = 1 << 8;
pub const S2: i64 = 1 << 16;
pub const H_FWD: i64 = 1 << 20;
pub const H_UPD: i64 = 127;

/// Runtime shape of a training-step circuit instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepShape {
    pub batch: usize,
    pub d_in: usize,
    pub out_f: usize,
    pub rank: usize,
}

pub const REFERENCE_SHAPE: StepShape = StepShape { batch: BATCH, d_in: D_IN, out_f: OUT_F, rank: RANK };

/// Mid-scale deployment shape used for MockProver-verified production runs.
pub const PROD_SHAPE: StepShape = StepShape { batch: 4, d_in: 16, out_f: 8, rank: 4 };

/// Row-index bookkeeping for the composed circuit.
#[derive(Clone, Debug)]
pub struct StepLayout {
    pub plan: ArenaPlan,
    pub shape: StepShape,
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

pub fn build_layout_shape(shape: StepShape) -> StepLayout {
    let (batch, d_in, out_f, rank) = (shape.batch, shape.d_in, shape.out_f, shape.rank);
    let mut plan = ArenaPlan::new();

    let x = grid(&mut plan, "x", batch, d_in);
    let d_y = grid(&mut plan, "dy", batch, out_f);
    let w = grid(&mut plan, "w", out_f, d_in);
    let a = grid(&mut plan, "a", rank, d_in);
    let b = grid(&mut plan, "b", out_f, rank);
    let main = grid(&mut plan, "main", batch, out_f);
    let proj = grid(&mut plan, "proj", batch, rank);
    let lora = grid(&mut plan, "lora", batch, out_f);
    let num = grid(&mut plan, "num", batch, out_f);
    let y = grid(&mut plan, "y", batch, out_f);
    let dbr = grid(&mut plan, "dbr", out_f, rank);
    let dbq = grid(&mut plan, "dbq", out_f, rank);
    let dat = grid(&mut plan, "dat", batch, rank);
    let dar = grid(&mut plan, "dar", rank, d_in);
    let daq = grid(&mut plan, "daq", rank, d_in);
    let b2 = grid(&mut plan, "b2", out_f, rank);
    let a2 = grid(&mut plan, "a2", rank, d_in);

    for r in 0..batch {
        for j in 0..out_f {
            // main[r][j] = sum_i x[r][i] * w[j][i]
            let prods: Vec<(i64, usize, usize)> =
                (0..d_in).map(|i| (1, x[r][i], w[j][i])).collect();
            plan.quad(prods, vec![(-1, main[r][j])], 0);
            // num[r][j] = main[r][j] * S + lora[r][j]
            plan.lin(vec![(1, num[r][j]), (-S, main[r][j]), (-1, lora[r][j])], 0);
        }
        for k in 0..rank {
            // proj[r][k] = sum_i x[r][i] * a[k][i]
            let prods: Vec<(i64, usize, usize)> =
                (0..d_in).map(|i| (1, x[r][i], a[k][i])).collect();
            plan.quad(prods, vec![(-1, proj[r][k])], 0);
            // dat[r][k] = sum_j d_y[r][j] * b[j][k]
            let prods: Vec<(i64, usize, usize)> =
                (0..out_f).map(|j| (1, d_y[r][j], b[j][k])).collect();
            plan.quad(prods, vec![(-1, dat[r][k])], 0);
        }
        for j in 0..out_f {
            // lora[r][j] = sum_k proj[r][k] * b[j][k]
            let prods: Vec<(i64, usize, usize)> =
                (0..rank).map(|k| (1, proj[r][k], b[j][k])).collect();
            plan.quad(prods, vec![(-1, lora[r][j])], 0);
        }
    }

    for r in 0..batch {
        for j in 0..out_f {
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

    for j in 0..out_f {
        for k in 0..rank {
            // dbr[j][k] = sum_r d_y[r][j] * proj[r][k]
            let prods: Vec<(i64, usize, usize)> =
                (0..batch).map(|r| (1, d_y[r][j], proj[r][k])).collect();
            plan.quad(prods, vec![(-1, dbr[j][k])], 0);
            let (_q, rr) = push_floordiv(&mut plan, dbr[j][k], S2 as u64, &format!("divb.{j}.{k}"));
            plan.lin(vec![(1, dbq[j][k]), (-1, _q)], 0);
            let _ = rr;
            plan.bind_instance(dbq[j][k]);
        }
    }

    for k in 0..rank {
        for i in 0..d_in {
            // dar[k][i] = sum_r dat[r][k] * x[r][i]
            let prods: Vec<(i64, usize, usize)> =
                (0..batch).map(|r| (1, dat[r][k], x[r][i])).collect();
            plan.quad(prods, vec![(-1, dar[k][i])], 0);
            let (_q, rr) = push_floordiv(&mut plan, dar[k][i], S2 as u64, &format!("diva.{k}.{i}"));
            plan.lin(vec![(1, daq[k][i]), (-1, _q)], 0);
            let _ = rr;
            plan.bind_instance(daq[k][i]);
        }
    }

    // Update with lr = 1/1 and int8 saturation: b2 = clip(b - dbq, 127)
    for j in 0..out_f {
        for k in 0..rank {
            let t = plan.push(&format!("b2t.{j}.{k}"));
            plan.lin(vec![(1, t), (-1, b[j][k]), (1, dbq[j][k])], 0);
            let c = push_clip(&mut plan, t, H_UPD as u64, &format!("clipb.{j}.{k}"));
            plan.lin(vec![(1, b2[j][k]), (-1, c)], 0);
        }
    }
    for k in 0..rank {
        for i in 0..d_in {
            let t = plan.push(&format!("a2t.{k}.{i}"));
            plan.lin(vec![(1, t), (-1, a[k][i]), (1, daq[k][i])], 0);
            let c = push_clip(&mut plan, t, H_UPD as u64, &format!("clipa.{k}.{i}"));
            plan.lin(vec![(1, a2[k][i]), (-1, c)], 0);
        }
    }

    // Norm bound over the update deltas (C3): sq = d^2, running sum, limbs.
    let mut sq_vars: Vec<usize> = Vec::new();
    for j in 0..out_f {
        for k in 0..rank {
            let sq = plan.push(&format!("sq.b.{j}.{k}"));
            plan.quad(vec![(-1, dbq[j][k], dbq[j][k])], vec![(1, sq)], 0);
            sq_vars.push(sq);
        }
    }
    for k in 0..rank {
        for i in 0..d_in {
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

    StepLayout { plan, shape, x, d_y, w, a, b, main, proj, lora, num, y, dbr, dbq, dat, dar, daq, b2, a2, acc, fl }
}

pub fn build_layout() -> StepLayout {
    build_layout_shape(REFERENCE_SHAPE)
}

pub struct StepPlanProvider;

impl PlanProvider for StepPlanProvider {
    fn build_plan() -> ArenaPlan {
        build_layout().plan
    }
}

/// Const-generic deployment-shape provider: `ProdStepCircuit<4, 16, 8, 4>`
/// is the same proven composition at production dimensions.
pub struct ShapeProvider<const BATCH_: usize, const D_IN_: usize, const OUT_F_: usize, const RANK_: usize>;

impl<const BATCH_: usize, const D_IN_: usize, const OUT_F_: usize, const RANK_: usize> PlanProvider
    for ShapeProvider<BATCH_, D_IN_, OUT_F_, RANK_>
{
    fn build_plan() -> ArenaPlan {
        build_layout_shape(StepShape { batch: BATCH_, d_in: D_IN_, out_f: OUT_F_, rank: RANK_ }).plan
    }
}

pub type ProdStepCircuit<const BATCH_: usize, const D_IN_: usize, const OUT_F_: usize, const RANK_: usize> =
    ArenaCircuit<ShapeProvider<BATCH_, D_IN_, OUT_F_, RANK_>>;

/// Integer-exact native reference of the training step (mirror of
/// `biozk.qlora.QuantizedLoRALinear`), valid at any `StepShape`.
#[derive(Clone, Debug)]
pub struct NativeStep {
    pub main: Vec<Vec<i64>>,
    pub proj: Vec<Vec<i64>>,
    pub lora: Vec<Vec<i64>>,
    pub num: Vec<Vec<i64>>,
    pub q_fwd: Vec<Vec<i64>>,
    pub r_fwd: Vec<Vec<i64>>,
    pub y: Vec<Vec<i64>>,
    pub db_raw: Vec<Vec<i64>>,
    pub db_q: Vec<Vec<i64>>,
    pub db_r: Vec<Vec<i64>>,
    pub da_tmp: Vec<Vec<i64>>,
    pub da_raw: Vec<Vec<i64>>,
    pub da_q: Vec<Vec<i64>>,
    pub da_r: Vec<Vec<i64>>,
    pub b2: Vec<Vec<i64>>,
    pub a2: Vec<Vec<i64>>,
    pub norm_sq: i128,
}

pub fn native_step(
    shape: StepShape,
    w_q: &[Vec<i64>],
    a_q: &[Vec<i64>],
    b_q: &[Vec<i64>],
    x: &[Vec<i64>],
    d_y: &[Vec<i64>],
) -> NativeStep {
    let (batch, d_in, out_f, rank) = (shape.batch, shape.d_in, shape.out_f, shape.rank);
    assert_eq!(x.len(), batch, "x batch mismatch");
    assert_eq!(d_y.len(), batch, "d_y batch mismatch");

    let main: Vec<Vec<i64>> = (0..batch)
        .map(|r| {
            (0..out_f)
                .map(|j| (0..d_in).map(|i| x[r][i] * w_q[j][i]).sum::<i64>())
                .collect()
        })
        .collect();
    let proj: Vec<Vec<i64>> = (0..batch)
        .map(|r| (0..rank).map(|k| (0..d_in).map(|i| x[r][i] * a_q[k][i]).sum::<i64>()).collect())
        .collect();
    let lora: Vec<Vec<i64>> = (0..batch)
        .map(|r| (0..out_f).map(|j| (0..rank).map(|k| proj[r][k] * b_q[j][k]).sum::<i64>()).collect())
        .collect();
    let num: Vec<Vec<i64>> = (0..batch)
        .map(|r| (0..out_f).map(|j| main[r][j] * S + lora[r][j]).collect())
        .collect();
    let qr: Vec<(i64, i64)> = num.iter().flatten().map(|&n| python_floor_div(n, S2)).collect();
    let mut q_fwd = vec![vec![0i64; out_f]; batch];
    let mut r_fwd = vec![vec![0i64; out_f]; batch];
    for r in 0..batch {
        for j in 0..out_f {
            let (q, rr) = qr[r * out_f + j];
            q_fwd[r][j] = q;
            r_fwd[r][j] = rr;
        }
    }
    let y: Vec<Vec<i64>> = q_fwd
        .iter()
        .map(|row| row.iter().map(|&q| clip_sym(q, H_FWD)).collect())
        .collect();

    let db_raw: Vec<Vec<i64>> = (0..out_f)
        .map(|j| (0..rank).map(|k| (0..batch).map(|r| d_y[r][j] * proj[r][k]).sum::<i64>()).collect())
        .collect();
    let db_qr: Vec<(i64, i64)> = db_raw.iter().flatten().map(|&v| python_floor_div(v, S2)).collect();
    let mut db_q = vec![vec![0i64; rank]; out_f];
    let mut db_r = vec![vec![0i64; rank]; out_f];
    for j in 0..out_f {
        for k in 0..rank {
            let (q, rr) = db_qr[j * rank + k];
            db_q[j][k] = q;
            db_r[j][k] = rr;
        }
    }

    let da_tmp: Vec<Vec<i64>> = (0..batch)
        .map(|r| (0..rank).map(|k| (0..out_f).map(|j| d_y[r][j] * b_q[j][k]).sum::<i64>()).collect())
        .collect();
    let da_raw: Vec<Vec<i64>> = (0..rank)
        .map(|k| (0..d_in).map(|i| (0..batch).map(|r| da_tmp[r][k] * x[r][i]).sum::<i64>()).collect())
        .collect();
    let da_qr: Vec<(i64, i64)> = da_raw.iter().flatten().map(|&v| python_floor_div(v, S2)).collect();
    let mut da_q = vec![vec![0i64; d_in]; rank];
    let mut da_r = vec![vec![0i64; d_in]; rank];
    for k in 0..rank {
        for i in 0..d_in {
            let (q, rr) = da_qr[k * d_in + i];
            da_q[k][i] = q;
            da_r[k][i] = rr;
        }
    }

    let b2: Vec<Vec<i64>> = (0..out_f)
        .map(|j| (0..rank).map(|k| clip_sym(b_q[j][k] - db_q[j][k], H_UPD)).collect())
        .collect();
    let a2: Vec<Vec<i64>> = (0..rank)
        .map(|k| (0..d_in).map(|i| clip_sym(a_q[k][i] - da_q[k][i], H_UPD)).collect())
        .collect();

    let norm_sq: i128 = db_q
        .iter()
        .flatten()
        .chain(da_q.iter().flatten())
        .map(|&d| d as i128 * d as i128)
        .sum();

    NativeStep { main, proj, lora, num, q_fwd, r_fwd, y, db_raw, db_q, db_r, da_tmp, da_raw, da_q, da_r, b2, a2, norm_sq }
}

/// Native witness + public instances at any shape, without Python vectors.
pub fn native_witness(
    shape: StepShape,
    w_q: &[Vec<i64>],
    a_q: &[Vec<i64>],
    b_q: &[Vec<i64>],
    x: &[Vec<i64>],
    d_y: &[Vec<i64>],
) -> (Vec<i64>, Vec<i64>) {
    let st = native_step(shape, w_q, a_q, b_q, x, d_y);
    let witness = StepWitness::build_shape(
        shape, w_q, a_q, b_q, x, d_y, &st.main, &st.proj, &st.lora, &st.num, &st.q_fwd,
        &st.r_fwd, &st.y, &st.db_raw, &st.db_q, &st.db_r, &st.da_tmp, &st.da_raw, &st.da_q,
        &st.da_r, st.norm_sq,
    );
    let mut instance: Vec<i64> = Vec::new();
    instance.extend(st.y.iter().flatten().copied());
    instance.extend(st.db_q.iter().flatten().copied());
    instance.extend(st.da_q.iter().flatten().copied());
    (witness, instance)
}

pub type StepCircuit = ArenaCircuit<StepPlanProvider>;

pub struct StepWitness;

impl StepWitness {
    /// Full witness aligned with the plan's variable rows, derived from the
    /// Python-exported case data (reference shape).
    #[allow(clippy::too_many_arguments)]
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
        db_r: &[Vec<i64>],
        da_tmp: &[Vec<i64>],
        da_raw: &[Vec<i64>],
        da_q: &[Vec<i64>],
        da_r: &[Vec<i64>],
        norm_sq: i128,
    ) -> Vec<i64> {
        Self::build_shape(
            REFERENCE_SHAPE, w_q, a_q, b_q, x, d_y, main, proj, lora, num, q_fwd, r_fwd, y,
            db_raw, db_q, db_r, da_tmp, da_raw, da_q, da_r, norm_sq,
        )
    }

    /// Shape-parameterized witness builder; fills every non-leaf gadget
    /// variable by name.
    #[allow(clippy::too_many_arguments)]
    pub fn build_shape(
        shape: StepShape,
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
        let (batch, d_in, out_f, rank) = (shape.batch, shape.d_in, shape.out_f, shape.rank);
        let layout = build_layout_shape(shape);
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
        for r in 0..batch {
            for j in 0..out_f {
                let qname = format!("qf.{r}.{j}");
                let rname = format!("rf.{r}.{j}");
                let idx = layout.plan.names.iter().position(|n| *n == qname).unwrap();
                wv[idx] = q_fwd[r][j];
                let idx = layout.plan.names.iter().position(|n| *n == rname).unwrap();
                wv[idx] = r_fwd[r][j];
                fill_clip(&layout.plan.names, &mut wv, &format!("clipy.{r}.{j}"), q_fwd[r][j], H_FWD);
            }
        }
        for j in 0..out_f {
            for k in 0..rank {
                fill_div(&layout.plan.names, &mut wv, &format!("divb.{j}.{k}"), db_raw[j][k], S2);
                let t = b_q[j][k] - db_q[j][k];
                let tidx = layout.plan.names.iter().position(|n| *n == format!("b2t.{j}.{k}")).unwrap();
                wv[tidx] = t;
                fill_clip(&layout.plan.names, &mut wv, &format!("clipb.{j}.{k}"), t, H_UPD);
                wv[layout.b2[j][k]] = clip_sym(t, H_UPD);
            }
        }
        for k in 0..rank {
            for i in 0..d_in {
                fill_div(&layout.plan.names, &mut wv, &format!("diva.{k}.{i}"), da_raw[k][i], S2);
                let t = a_q[k][i] - da_q[k][i];
                let tidx = layout.plan.names.iter().position(|n| *n == format!("a2t.{k}.{i}")).unwrap();
                wv[tidx] = t;
                fill_clip(&layout.plan.names, &mut wv, &format!("clipa.{k}.{i}"), t, H_UPD);
                wv[layout.a2[k][i]] = clip_sym(t, H_UPD);
            }
        }
        let mut running: i128 = 0;
        let mut sq_idx = 0usize;
        let deltas: Vec<i64> = db_q.iter().flatten().copied().chain(da_q.iter().flatten().copied()).collect();
        for &d in &deltas {
            let sq_name = if sq_idx < out_f * rank {
                format!("sq.b.{}.{}", sq_idx / rank, sq_idx % rank)
            } else {
                let t = sq_idx - out_f * rank;
                format!("sq.a.{}.{}", t / d_in, t % d_in)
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
    let (q, r) = python_floor_div(x, divisor);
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
