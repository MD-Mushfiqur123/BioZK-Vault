//! Production-shape C2 benchmark harness — data source for paper Figure 2.
//!
//! Sweeps deployment shapes, reports witness/variable counts, constraint
//! counts, MockProver-verified k, and a real IPA prover roundtrip where it
//! fits in typical sandbox memory. Run:
//!
//!   cargo run --release -p biozk-circuits --example prod_bench
//!   cargo run --release -p biozk-circuits --example prod_bench -- 5
//!
//! (the argument extends the sweep to the larger deployment shapes, which
//! are the intended ICICLE-GPU rows). Output is CSV on stdout:
//! batch,d_in,out_f,rank,vars,constraints,k,mock_ok,mock_ms,
//! ipa_ok,proof_bytes,setup_ms,prove_ms,verify_ms

use std::time::Instant;

use biozk_circuits::proofs::ipa_roundtrip;
use biozk_circuits::step::{build_layout_shape, native_witness, StepShape};
use halo2_proofs::dev::MockProver;
use rand_core::OsRng;

use biozk_circuits::{f, F};

fn tensor(shape: (usize, usize), seed: u64, lo: i64, hi: i64) -> Vec<Vec<i64>> {
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        lo + (s % (hi - lo + 1) as u64) as i64
    };
    (0..shape.0).map(|_| (0..shape.1).map(|_| next()).collect()).collect()
}

fn to_field(v: &[i64]) -> Vec<F> {
    v.iter().map(|&x| if x < 0 { -f((-x) as u64) } else { f(x as u64) }).collect()
}

fn mock_k(n_vars: usize) -> u32 {
    (n_vars as u64).next_power_of_two().trailing_zeros() + 1
}

fn run_one<const B: usize, const DI: usize, const OF: usize, const R: usize>(
    shape: StepShape,
    witness: Vec<i64>,
    instance: Vec<i64>,
    n_cons: usize,
    with_ipa: bool,
) -> String {
    let n_vars = witness.len();
    let k = mock_k(n_vars);
    let circuit = biozk_circuits::step::ProdStepCircuit::<B, DI, OF, R>::new(witness);
    let t0 = Instant::now();
    let mock_ok = match MockProver::<F>::run(k, &circuit, vec![to_field(&instance)]) {
        Ok(p) => p.verify().is_ok(),
        Err(_) => false,
    };
    let mock_ms = t0.elapsed().as_millis();

    let ipa_col = if with_ipa {
        let prover_bytes = 8usize * (1usize << k) * n_cons * 32;
        if prover_bytes <= 1_000_000_000 {
            match ipa_roundtrip(k, &circuit, &[to_field(&instance)], OsRng) {
                Ok((ok, art)) => format!(
                    "{},{},{},{},{}",
                    ok, art.proof_size(), art.timings.setup_ms, art.timings.prove_ms, art.timings.verify_ms
                ),
                Err(e) => format!("error({e}),,,,"),
            }
        } else {
            "skipped(prover-memory),,,,,".to_string()
        }
    } else {
        "not-run,,,,,".to_string()
    };

    format!(
        "{},{},{},{},{},{},{},{},{},{ipa_col}",
        shape.batch, shape.d_in, shape.out_f, shape.rank, n_vars, n_cons, k, mock_ok, mock_ms
    )
}

fn main() {
    // Default sweep covers the shapes verifiable in-sandbox; pass a number
    // (e.g. `cargo run --release --example prod_bench -- 5`) to include the
    // larger deployment shapes — those are the intended ICICLE-GPU rows.
    let max_shapes: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(3);
    println!("batch,d_in,out_f,rank,vars,constraints,k,mock_ok,mock_ms,ipa_ok,proof_bytes,setup_ms,prove_ms,verify_ms");
    let shapes = [
        StepShape { batch: 2, d_in: 4, out_f: 3, rank: 2 },
        StepShape { batch: 2, d_in: 8, out_f: 4, rank: 2 },
        StepShape { batch: 4, d_in: 16, out_f: 8, rank: 4 },
        StepShape { batch: 8, d_in: 32, out_f: 16, rank: 8 },
        StepShape { batch: 8, d_in: 64, out_f: 32, rank: 8 },
    ];
    for (n, &shape) in shapes.iter().take(max_shapes).enumerate() {
        let (w_q, a_q) = (
            tensor((shape.out_f, shape.d_in), 100 + n as u64, -127, 127),
            tensor((shape.rank, shape.d_in), 200 + n as u64, -40, 40),
        );
        let b_q = tensor((shape.out_f, shape.rank), 300 + n as u64, -10, 10);
        let x = tensor((shape.batch, shape.d_in), 400 + n as u64, -100, 100);
        let d_y = tensor((shape.batch, shape.out_f), 500 + n as u64, -30, 30);
        let (witness, instance) = native_witness(shape, &w_q, &a_q, &b_q, &x, &d_y);
        let n_cons = build_layout_shape(shape).plan.cons.len();
        let with_ipa = n == 0;

        let row = match (shape.batch, shape.d_in, shape.out_f, shape.rank) {
            (2, 4, 3, 2) => run_one::<2, 4, 3, 2>(shape, witness, instance, n_cons, with_ipa),
            (2, 8, 4, 2) => run_one::<2, 8, 4, 2>(shape, witness, instance, n_cons, with_ipa),
            (4, 16, 8, 4) => run_one::<4, 16, 8, 4>(shape, witness, instance, n_cons, with_ipa),
            (8, 32, 16, 8) => run_one::<8, 32, 16, 8>(shape, witness, instance, n_cons, with_ipa),
            (8, 64, 32, 8) => run_one::<8, 64, 32, 8>(shape, witness, instance, n_cons, with_ipa),
            _ => unreachable!("unknown bench shape"),
        };
        println!("{row}");
    }
}
