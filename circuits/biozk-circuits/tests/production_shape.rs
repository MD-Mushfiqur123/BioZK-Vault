//! Production-shape C2 validation.
//!
//! The reference shape is cross-checked against Python vectors; at
//! deployment shapes there are no exported vectors, so `native_step` (the
//! integer-exact Rust mirror of `biozk.qlora`) generates witnesses. This
//! test first pins the native reference to the Python vectors, then proves
//! the same composition at the production shape.

use biozk_circuits::proofs::ipa_roundtrip;
use biozk_circuits::step::{
    native_step, native_witness, ProdStepCircuit, REFERENCE_SHAPE, StepCircuit, StepShape, PROD_SHAPE,
};
use halo2_proofs::arithmetic::Field;
use halo2_proofs::dev::MockProver;
use rand_core::OsRng;

use biozk_circuits::{f, F};

fn mat_f(v: &Vec<Vec<serde_json::Value>>) -> Vec<Vec<i64>> {
    v.iter().map(|row| row.iter().map(|x| x.as_i64().unwrap()).collect()).collect()
}

fn load_vectors() -> serde_json::Value {
    serde_json::from_str(include_str!("../vectors/vectors.json")).expect("vectors.json parses")
}

fn to_field(v: &[i64]) -> Vec<F> {
    v.iter().map(|&x| if x < 0 { -f((-x) as u64) } else { f(x as u64) }).collect()
}

/// Deterministic int8-ish tensor for arbitrary shapes (xorshift LCG).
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

fn mock_k(n_vars: usize) -> u32 {
    (n_vars as u64).next_power_of_two().trailing_zeros() + 1
}

#[test]
fn native_reference_matches_python_vectors() {
    let doc = load_vectors();
    for case in doc["c2_step"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let w_q = mat_f(&serde_json::from_value(case["w_q"].clone()).unwrap());
        let a_q = mat_f(&serde_json::from_value(case["a_q"].clone()).unwrap());
        let b_q = mat_f(&serde_json::from_value(case["b_q"].clone()).unwrap());
        let x = mat_f(&serde_json::from_value(case["x"].clone()).unwrap());
        let d_y = mat_f(&serde_json::from_value(case["d_y"].clone()).unwrap());

        let st = native_step(REFERENCE_SHAPE, &w_q, &a_q, &b_q, &x, &d_y);

        let check = |got: &[Vec<i64>], key: &str| {
            let want = mat_f(&serde_json::from_value(case[key].clone()).unwrap());
            assert_eq!(got, &want, "native {key} mismatch for {name}");
        };
        check(&st.main, "main");
        check(&st.proj, "proj");
        check(&st.lora, "lora");
        check(&st.num, "num");
        check(&st.q_fwd, "q_fwd");
        check(&st.r_fwd, "r_fwd");
        check(&st.y, "y");
        check(&st.db_raw, "db_raw");
        check(&st.db_q, "db_q");
        check(&st.db_r, "db_r");
        check(&st.da_tmp, "da_tmp");
        check(&st.da_raw, "da_raw");
        check(&st.da_q, "da_q");
        check(&st.da_r, "da_r");

        let py_norm: i128 = case["norm_sq"].as_str().unwrap().parse().unwrap();
        assert_eq!(st.norm_sq, py_norm, "native norm_sq mismatch for {name}");

        check(&st.b2, "b2");
        check(&st.a2, "a2");
    }
}

#[test]
fn production_shape_step_accepted_by_mock_prover() {
    let (w_q, a_q) = (tensor((PROD_SHAPE.out_f, PROD_SHAPE.d_in), 11, -127, 127), tensor((PROD_SHAPE.rank, PROD_SHAPE.d_in), 12, -40, 40));
    let b_q = tensor((PROD_SHAPE.out_f, PROD_SHAPE.rank), 13, -10, 10);
    let x = tensor((PROD_SHAPE.batch, PROD_SHAPE.d_in), 14, -100, 100);
    let d_y = tensor((PROD_SHAPE.batch, PROD_SHAPE.out_f), 15, -30, 30);

    let (witness, instance) = native_witness(PROD_SHAPE, &w_q, &a_q, &b_q, &x, &d_y);
    let k = mock_k(witness.len());
    println!("prod shape {PROD_SHAPE:?}: {} witness vars, k={k}", witness.len());

    let circuit = ProdStepCircuit::<4, 16, 8, 4>::new(witness.clone());
    let prover = MockProver::<F>::run(k, &circuit, vec![to_field(&instance)]).expect("synthesis");
    prover.verify().expect("production-shape step must satisfy the circuit");

    let mut bad_witness = witness.clone();
    let y00 = biozk_circuits::step::build_layout_shape(PROD_SHAPE).y[0][0];
    bad_witness[y00] += 1;
    let mut bad_inst = to_field(&instance);
    bad_inst[0] = bad_inst[0] + f(1);
    let circuit = ProdStepCircuit::<4, 16, 8, 4>::new(bad_witness);
    let prover = MockProver::<F>::run(k, &circuit, vec![bad_inst]).expect("synthesis");
    assert!(prover.verify().is_err(), "tampered public output must be rejected");
}

#[test]
fn mid_shape_step_real_ipa_roundtrip() {
    let shape = StepShape { batch: 2, d_in: 8, out_f: 4, rank: 2 };
    let (w_q, a_q) = (tensor((shape.out_f, shape.d_in), 21, -127, 127), tensor((shape.rank, shape.d_in), 22, -40, 40));
    let b_q = tensor((shape.out_f, shape.rank), 23, -10, 10);
    let x = tensor((shape.batch, shape.d_in), 24, -100, 100);
    let d_y = tensor((shape.batch, shape.out_f), 25, -30, 30);

    let (witness, instance) = native_witness(shape, &w_q, &a_q, &b_q, &x, &d_y);
    let k = mock_k(witness.len()).max(11);
    println!("mid shape {shape:?}: {} witness vars, k={k}", witness.len());

    let circuit = ProdStepCircuit::<2, 8, 4, 2>::new(witness);
    let (ok, art) = ipa_roundtrip(k, &circuit, &[to_field(&instance)], OsRng).expect("roundtrip");
    assert!(ok, "mid-shape step IPA proof must verify");
    println!("mid-shape step: proof {} bytes, setup {}ms, prove {}ms, verify {}ms",
        art.proof_size(), art.timings.setup_ms, art.timings.prove_ms, art.timings.verify_ms);

    let mut forged = to_field(&instance);
    forged[0] = forged[0] + f(1);
    let (ok, _) = ipa_roundtrip(k, &circuit, &[forged], OsRng).expect("roundtrip");
    assert!(!ok, "forged public output must be rejected by the IPA verifier");
}

#[test]
fn reference_shape_circuit_type_is_unchanged() {
    let doc = load_vectors();
    let case = &doc["c2_step"][0];
    let w_q = mat_f(&serde_json::from_value(case["w_q"].clone()).unwrap());
    let a_q = mat_f(&serde_json::from_value(case["a_q"].clone()).unwrap());
    let b_q = mat_f(&serde_json::from_value(case["b_q"].clone()).unwrap());
    let x = mat_f(&serde_json::from_value(case["x"].clone()).unwrap());
    let d_y = mat_f(&serde_json::from_value(case["d_y"].clone()).unwrap());
    let (witness, instance) = native_witness(REFERENCE_SHAPE, &w_q, &a_q, &b_q, &x, &d_y);
    let circuit = StepCircuit::new(witness);
    let prover = MockProver::<F>::run(11, &circuit, vec![to_field(&instance)]).expect("synthesis");
    prover.verify().expect("reference-shape native witness must satisfy StepCircuit");
}
