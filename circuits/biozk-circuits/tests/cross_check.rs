//! Cross-checks of the Halo2 circuits against Python-exported reference
//! vectors (tools/export_vectors.py). These prove circuit semantics ==
//! executed semantics of the Stage-1 Python reference.

use biozk_circuits::arena::{ArenaCircuit, ArenaPlan, Cons};
use biozk_circuits::c1::{C1Circuit, C1Witness};
use biozk_circuits::poseidon2::load_params;
use biozk_circuits::divclip::{
    clip_sym, clip_witness, python_floor_div, ClipTestCase, CLIP_TEST_H, FLOORDIV_TEST_C, FloorDivTestCase,
};
use biozk_circuits::lane::{LaneCircuit, LANES};
use biozk_circuits::norm::{limbs, norm_sq, NormCircuit};
use biozk_circuits::step::{StepCircuit, StepWitness, BATCH, D_IN, OUT_F, RANK};
use biozk_circuits::{decimal_to_f, f, signed_to_f, F};
use halo2_proofs::{arithmetic::Field, dev::MockProver};

fn dec_vec(v: &[serde_json::Value]) -> Vec<F> {
    v.iter().map(|x| decimal_to_f(x.as_str().unwrap())).collect()
}

fn load_vectors() -> serde_json::Value {
    let raw = include_str!("../vectors/vectors.json");
    serde_json::from_str(raw).expect("vectors.json parses")
}

fn mat_f(v: &Vec<Vec<serde_json::Value>>) -> Vec<Vec<i64>> {
    v.iter().map(|row| row.iter().map(|x| x.as_i64().unwrap()).collect()).collect()
}

/// Fast integer evaluation of every arena constraint against a witness;
/// prints the first violations with variable names so witness/plan
/// mismatches are debuggable without the field prover.
fn report_cons_violations(plan: &ArenaPlan, wv: &[i64], label: &str) {
    let mut full = wv.to_vec();
    full.resize(plan.names.len(), 0);
    for &(parent, lo, hi) in plan.derived.iter() {
        let w = full[parent];
        full[lo] = w & 0xFF;
        full[hi] = (w >> 8) & 0xFF;
    }
    let wv: &[i64] = &full;
    let mut bad = 0usize;
    for (k, c) in plan.cons.iter().enumerate() {
        let ev = |v: usize| wv[v] as i128;
        let (ok, desc) = match c {
            Cons::Lin { terms, const_term, .. } => {
                let s: i128 = terms.iter().map(|(co, v)| *co as i128 * ev(*v)).sum::<i128>() + const_term;
                let d: String = terms.iter().map(|(co, v)| format!("{co}*{}={}", plan.names[*v], ev(*v))).collect::<Vec<_>>().join(" + ");
                (s == 0, format!("lin[{d} + {const_term}] = {s}"))
            }
            Cons::QuadSum { prods, terms, const_term, .. } => {
                let ps: i128 = prods.iter().map(|(co, a, b)| *co as i128 * ev(*a) * ev(*b)).sum::<i128>();
                let s: i128 = ps + terms.iter().map(|(co, v)| *co as i128 * ev(*v)).sum::<i128>() + const_term;
                let d: String = prods.iter().map(|(co, a, b)| format!("{co}*{}*{}", plan.names[*a], plan.names[*b])).collect::<Vec<_>>().join(" + ");
                (s == 0, format!("quad[{d} | {s}]"))
            }
        };
        if !ok {
            bad += 1;
            if bad <= 5 {
                println!("[{label}] cons#{k} anchor={} VIOLATED: {}", c.anchor(), desc);
            }
        }
    }
    assert_eq!(bad, 0, "[{label}] {bad} arena constraints violated over i128 witness");
}

#[test]
fn c0_lane_decomposition_matches_python() {
    let doc = load_vectors();
    for case in doc["c0_packing"].as_array().unwrap() {
        let elements: Vec<F> = case["elements"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| decimal_to_f(e.as_str().unwrap()))
            .collect();
        let digits: Vec<Vec<u64>> = case["digits_lsb"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect())
            .collect();
        assert!(case["roundtrip_ok"].as_bool().unwrap(), "python roundtrip failed");
        let circuit = LaneCircuit { elements: elements.clone(), digits: digits.clone() };
        let prover = MockProver::<F>::run(10, &circuit, vec![elements.clone()]).expect("synthesis");
        prover.verify().expect(&format!("lane circuit should accept {}", case["name"]));
        assert_eq!(digits.len(), elements.len());
        for d in &digits {
            assert_eq!(d.len(), LANES);
        }
    }
}

#[test]
fn c0_rejects_element_above_4_pow_126() {
    // 4^126 = 2^252 fits the field but has a nonzero final carry: the
    // packing-bound closure must reject it.
    let mut v = F::ONE;
    for _ in 0..126 {
        v = v * f(4);
    }
    let digits = vec![0u64; LANES];
    let circuit = LaneCircuit { elements: vec![v], digits: vec![digits] };
    let prover = MockProver::<F>::run(10, &circuit, vec![vec![v]]).expect("synthesis");
    assert!(prover.verify().is_err(), "4^126 must be rejected");
}

#[test]
fn c3_norm_bound_matches_python() {
    let doc = load_vectors();
    for case in doc["c3_norm"].as_array().unwrap() {
        let deltas: Vec<i64> = case["deltas"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
        let expect_valid = case["expect_valid"].as_bool().unwrap();
        let total = norm_sq(&deltas);
        let py_norm: i128 = case["norm_sq"].as_str().unwrap().parse().unwrap();
        assert_eq!(total, py_norm, "python norm mismatch for {}", case["name"]);
        let fl = limbs(total);
        let py_limbs: Vec<u64> = case["limbs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().parse().unwrap())
            .collect();
        assert_eq!(fl.to_vec(), py_limbs, "limb decomposition mismatch for {}", case["name"]);
        let circuit = NormCircuit { deltas: deltas.clone() };
        let prover = MockProver::<F>::run(17, &circuit, vec![]).expect("synthesis");
        match prover.verify() {
            Ok(()) => assert!(expect_valid, "norm {} should be rejected", case["name"]),
            Err(fails) => {
                assert!(!expect_valid, "norm {} should be accepted: {:?}", case["name"], fails);
            }
        }
    }
}

#[test]
fn c2_clip_gadget_matches_python_clip() {
    for &t in &[-(1 << 21), -(1 << 20) - 1, -(1 << 20), -5, 0, 5, (1 << 20) - 1, 1 << 20, 1 << 21] {
        let expected = clip_sym(t, CLIP_TEST_H as i64);
        let ws = clip_witness(t, CLIP_TEST_H as i64).expect("in range");
        let c = *ws.last().unwrap();
        assert_eq!(c, expected, "clip witness wrong for t={t}");
        let mut witness = vec![0i64; 19];
        witness[0] = 0;
        witness[1] = t;
        witness[2..].copy_from_slice(&ws);
        let circuit = ArenaCircuit::<ClipTestCase>::new(witness.clone());
        let prover = MockProver::<F>::run(11, &circuit, vec![vec![signed_to_f(c)]])
            .expect("synthesis");
        prover.verify().expect(&format!("clip should accept t={t}"));

        let mut bad = witness.clone();
        bad[18] += 1;
        let circuit = ArenaCircuit::<ClipTestCase>::new(bad);
        let prover = MockProver::<F>::run(11, &circuit, vec![vec![signed_to_f(c)]]).expect("synthesis");
        assert!(prover.verify().is_err(), "tampered clip output must be rejected for t={t}");
    }
}

#[test]
fn c2_floordiv_gadget_matches_python() {
    for &x in &[-100000i64, -65535, -65536, -65537, -1, 0, 1, 65535, 65536, 123456] {
        let (q, r) = python_floor_div(x, FLOORDIV_TEST_C as i64);
        let witness = vec![0, x, q, r];
        let circuit = ArenaCircuit::<FloorDivTestCase>::new(witness);
        let prover = MockProver::<F>::run(11, &circuit, vec![vec![signed_to_f(q), signed_to_f(r)]])
            .expect("synthesis");
        prover.verify().expect(&format!("floordiv should accept x={x}"));
        // Verify Python floor semantics: q*S2 + r == x with 0 <= r < S2.
        assert_eq!(q * (FLOORDIV_TEST_C as i64) + r, x);
        assert!((0..FLOORDIV_TEST_C as i64).contains(&r));
    }
}

#[test]
fn c2_composed_step_matches_python() {
    let doc = load_vectors();
    for case in doc["c2_step"].as_array().unwrap() {
        let w_q = mat_f(&serde_json::from_value(case["w_q"].clone()).unwrap());
        let a_q = mat_f(&serde_json::from_value(case["a_q"].clone()).unwrap());
        let b_q = mat_f(&serde_json::from_value(case["b_q"].clone()).unwrap());
        let x = mat_f(&serde_json::from_value(case["x"].clone()).unwrap());
        let d_y = mat_f(&serde_json::from_value(case["d_y"].clone()).unwrap());
        let main = mat_f(&serde_json::from_value(case["main"].clone()).unwrap());
        let proj = mat_f(&serde_json::from_value(case["proj"].clone()).unwrap());
        let lora = mat_f(&serde_json::from_value(case["lora"].clone()).unwrap());
        let num = mat_f(&serde_json::from_value(case["num"].clone()).unwrap());
        let q_fwd = mat_f(&serde_json::from_value(case["q_fwd"].clone()).unwrap());
        let r_fwd = mat_f(&serde_json::from_value(case["r_fwd"].clone()).unwrap());
        let y = mat_f(&serde_json::from_value(case["y"].clone()).unwrap());
        let db_raw = mat_f(&serde_json::from_value(case["db_raw"].clone()).unwrap());
        let db_q = mat_f(&serde_json::from_value(case["db_q"].clone()).unwrap());
        let db_r = mat_f(&serde_json::from_value(case["db_r"].clone()).unwrap());
        let da_tmp = mat_f(&serde_json::from_value(case["da_tmp"].clone()).unwrap());
        let da_raw = mat_f(&serde_json::from_value(case["da_raw"].clone()).unwrap());
        let da_q = mat_f(&serde_json::from_value(case["da_q"].clone()).unwrap());
        let da_r = mat_f(&serde_json::from_value(case["da_r"].clone()).unwrap());
        let norm_sq: i128 = case["norm_sq"].as_str().unwrap().parse().unwrap();

        assert_eq!((x.len(), x[0].len()), (BATCH, D_IN));
        assert_eq!((w_q.len(), w_q[0].len()), (OUT_F, D_IN));
        assert_eq!((a_q.len(), a_q[0].len()), (RANK, D_IN));
        assert_eq!((b_q.len(), b_q[0].len()), (OUT_F, RANK));

        let witness = StepWitness::build(
            &w_q, &a_q, &b_q, &x, &d_y, &main, &proj, &lora, &num, &q_fwd, &r_fwd, &y, &db_raw, &db_q, &db_r,
            &da_tmp, &da_raw, &da_q, &da_r, norm_sq,
        );
        let mut instance: Vec<i64> = Vec::new();
        instance.extend(y.iter().flatten().copied());
        instance.extend(db_q.iter().flatten().copied());
        instance.extend(da_q.iter().flatten().copied());
        let inst_f: Vec<F> = instance.iter().map(|v| {
            if *v < 0 {
                -f((-*v) as u64)
            } else {
                f(*v as u64)
            }
        }).collect();
        report_cons_violations(&biozk_circuits::step::build_layout().plan, &witness, case["name"].as_str().unwrap());

        let circuit = StepCircuit::new(witness.clone());
        let prover = MockProver::<F>::run(11, &circuit, vec![inst_f.clone()]).expect("synthesis");
        prover
            .verify()
            .expect(&format!("composed step should accept {}", case["name"]));

        // Tamper with one public output (y[0][0]) and expect rejection.
        let mut bad_witness = witness.clone();
        let y00 = bad_witness.iter().enumerate()
            .find(|(i, w)| **w == y[0][0] && *i > 0)
            .map(|(i, _)| i);
        if let Some(i) = y00 {
            bad_witness[i] = y[0][0] + 1;
            let bad_inst = {
                let mut v = inst_f.clone();
                v[0] = if y[0][0] + 1 < 0 { -f((-(y[0][0] + 1)) as u64) } else { f((y[0][0] + 1) as u64) };
                v
            };
            let circuit = StepCircuit::new(bad_witness);
            let prover = MockProver::<F>::run(11, &circuit, vec![bad_inst]).expect("synthesis");
            assert!(prover.verify().is_err(), "tampered y must be rejected for {}", case["name"]);
        }
    }
}

// ---------------------------------------------------------------------------
// C1: Poseidon2 provenance circuit
// ---------------------------------------------------------------------------

fn c1_merkle_case(doc: &serde_json::Value) -> serde_json::Value {
    doc["c1_provenance"]["merkle"].clone()
}

#[test]
fn c1_poseidon2_permutation_matches_python() {
    let doc = load_vectors();
    let params = load_params();
    for pv in doc["c1_provenance"]["permutations"].as_array().unwrap() {
        let inp = dec_vec(pv["state_in"].as_array().unwrap());
        let expected = dec_vec(pv["state_out"].as_array().unwrap());
        assert_eq!(params.permute(&inp), expected, "perm {}", pv["name"].as_str().unwrap());
    }
}

#[test]
fn c1_leaf_sponge_and_auth_path_match_python() {
    let doc = load_vectors();
    let m = c1_merkle_case(&doc);
    let params = load_params();
    let site = m["site_f"].as_u64().unwrap();
    let idx = m["block_index"].as_u64().unwrap();
    let elements: Vec<u64> =
        m["elements"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();

    let leaf = params.leaf_hash(f(site), f(idx), &elements);
    assert_eq!(leaf, decimal_to_f(m["leaf"].as_str().unwrap()), "leaf sponge parity");

    let siblings: Vec<F> = dec_vec(m["siblings"].as_array().unwrap());
    let bits: Vec<u64> = m["bits"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
    let mut current = leaf;
    for (sib, &b) in siblings.iter().zip(&bits) {
        current = if b == 0 { params.hash_pair(current, *sib) } else { params.hash_pair(*sib, current) };
    }
    assert_eq!(current, decimal_to_f(m["root"].as_str().unwrap()), "root parity");
}

#[test]
fn c1_inclusion_circuit_accepts_honest_path() {
    let doc = load_vectors();
    let m = c1_merkle_case(&doc);
    let site = m["site_f"].as_u64().unwrap();
    let idx = m["block_index"].as_u64().unwrap();
    let elements: [u64; 4] = m["elements"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let siblings: [F; 3] = dec_vec(m["siblings"].as_array().unwrap()).try_into().unwrap();
    let bits: [u64; 3] =
        m["bits"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect::<Vec<_>>().try_into().unwrap();
    let root = decimal_to_f(m["root"].as_str().unwrap());

    let witness = C1Witness::build(site, idx, elements, siblings, bits);
    assert_eq!(witness.root(), root, "software witness root must equal vector root");
    let circuit = C1Circuit { witness };
    let prover = MockProver::<F>::run(10, &circuit, vec![vec![root]]).expect("synthesis");
    prover.verify().expect("c1 inclusion circuit should accept the honest path");
}

#[test]
fn c1_inclusion_circuit_rejects_tampering() {
    let doc = load_vectors();
    let m = c1_merkle_case(&doc);
    let site = m["site_f"].as_u64().unwrap();
    let idx = m["block_index"].as_u64().unwrap();
    let elements: [u64; 4] = m["elements"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let siblings: [F; 3] = dec_vec(m["siblings"].as_array().unwrap()).try_into().unwrap();
    let bits: [u64; 3] =
        m["bits"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect::<Vec<_>>().try_into().unwrap();
    let root = decimal_to_f(m["root"].as_str().unwrap());

    // (1) forged public root
    let witness = C1Witness::build(site, idx, elements, siblings, bits);
    let circuit = C1Circuit { witness };
    let prover = MockProver::<F>::run(10, &circuit, vec![vec![root + f(1)]]).expect("synthesis");
    assert!(prover.verify().is_err(), "forged root must be rejected");

    // (2) flipped path bit: witness internally consistent but roots a different tree
    let flipped = [if bits[0] == 0 { 1 } else { 0 }, bits[1], bits[2]];
    let witness = C1Witness::build(site, idx, elements, siblings, flipped);
    assert_ne!(witness.root(), root, "flipped bit must change the recomputed root");
    let circuit = C1Circuit { witness };
    let prover = MockProver::<F>::run(10, &circuit, vec![vec![root]]).expect("synthesis");
    assert!(prover.verify().is_err(), "flipped path bit must be rejected");

    // (3) tampered sibling hash
    let tampered = [siblings[0] + f(1), siblings[1], siblings[2]];
    let witness = C1Witness::build(site, idx, elements, tampered, bits);
    assert_ne!(witness.root(), root, "tampered sibling must change the recomputed root");
    let circuit = C1Circuit { witness };
    let prover = MockProver::<F>::run(10, &circuit, vec![vec![root]]).expect("synthesis");
    assert!(prover.verify().is_err(), "tampered sibling must be rejected");
}
