//! Real-prover smoke tests: MockProver-checked circuits must also survive
//! the actual halo2 PLONK prover + IPA verifier, with serialized proofs and
//! rejection of tampered public inputs.

use biozk_circuits::arena::ArenaCircuit;
use biozk_circuits::c1::C1Circuit;
use biozk_circuits::divclip::FloorDivTestCase;
use biozk_circuits::c1::C1Witness;
use biozk_circuits::divclip::{python_floor_div, FLOORDIV_TEST_C};
use biozk_circuits::lane::LaneCircuit;
use biozk_circuits::norm::NormCircuit;
use biozk_circuits::proofs::ipa_roundtrip;
use biozk_circuits::step::{StepCircuit, StepWitness, BATCH, D_IN, OUT_F, RANK};
use biozk_circuits::{decimal_to_f, f, signed_to_f, F};
use halo2_proofs::dev::MockProver;
use rand_core::OsRng;

fn load_vectors() -> serde_json::Value {
    serde_json::from_str(include_str!("../vectors/vectors.json")).expect("vectors.json parses")
}

fn mat_f(v: &Vec<Vec<serde_json::Value>>) -> Vec<Vec<i64>> {
    v.iter().map(|row| row.iter().map(|x| x.as_i64().unwrap()).collect()).collect()
}

#[test]
fn ipa_lane_roundtrip_accepts_and_rejects() {
    let doc = load_vectors();
    let case = &doc["c0_packing"][0];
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
    let circuit = LaneCircuit { elements: elements.clone(), digits: digits.clone() };
    assert!(MockProver::<F>::run(10, &circuit, vec![elements.clone()]).unwrap().verify().is_ok());

    let (ok, art) = ipa_roundtrip(10, &circuit, &[elements.clone()], OsRng).expect("roundtrip");
    assert!(ok, "lane IPA proof must verify");
    assert!(art.proof_size() > 0);
    println!("lane k=10: proof {} bytes, setup {}ms, prove {}ms, verify {}ms",
        art.proof_size(), art.timings.setup_ms, art.timings.prove_ms, art.timings.verify_ms);

    let mut forged = elements.clone();
    forged[0] = forged[0] + f(1);
    let (ok, _) = ipa_roundtrip(10, &circuit, &[forged], OsRng).expect("roundtrip");
    assert!(!ok, "forged public element must be rejected");
}

#[test]
fn ipa_c1_inclusion_roundtrip_accepts_and_rejects() {
    let doc = load_vectors();
    let m = &doc["c1_provenance"]["merkle"];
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
    let siblings: [F; 3] = m["siblings"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| decimal_to_f(x.as_str().unwrap()))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let bits: [u64; 3] =
        m["bits"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect::<Vec<_>>().try_into().unwrap();
    let root = decimal_to_f(m["root"].as_str().unwrap());

    let circuit = C1Circuit { witness: C1Witness::build(site, idx, elements, siblings, bits) };
    let (ok, art) = ipa_roundtrip(10, &circuit, &[vec![root]], OsRng).expect("roundtrip");
    assert!(ok, "c1 IPA proof must verify");
    println!("c1 k=10: proof {} bytes, setup {}ms, prove {}ms, verify {}ms",
        art.proof_size(), art.timings.setup_ms, art.timings.prove_ms, art.timings.verify_ms);

    let (ok, _) = ipa_roundtrip(10, &circuit, &[vec![root + f(1)]], OsRng).expect("roundtrip");
    assert!(!ok, "forged root must be rejected by the IPA verifier");
}

#[test]
fn ipa_norm_roundtrip_accepts() {
    let doc = load_vectors();
    let case = doc["c3_norm"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["expect_valid"].as_bool().unwrap())
        .expect("valid norm case")
        .clone();
    let deltas: Vec<i64> = case["deltas"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
    let circuit = NormCircuit { deltas: deltas.clone() };
    let (ok, art) = ipa_roundtrip(17, &circuit, &[], OsRng).expect("roundtrip");
    assert!(ok, "norm IPA proof must verify");
    println!("norm k=17 ({} deltas): proof {} bytes, setup {}ms, prove {}ms, verify {}ms",
        deltas.len(), art.proof_size(), art.timings.setup_ms, art.timings.prove_ms, art.timings.verify_ms);
}

#[test]
fn ipa_floordiv_roundtrip_accepts() {
    let x = -123456i64;
    let (q, r) = python_floor_div(x, FLOORDIV_TEST_C as i64);
    let fd = ArenaCircuit::<FloorDivTestCase>::new(vec![0, x, q, r]);
    let inst = vec![signed_to_f(q), signed_to_f(r)];
    let (ok, art) = ipa_roundtrip(11, &fd, &[inst], OsRng).expect("roundtrip");
    assert!(ok, "floor-div IPA proof must verify");
    println!("floordiv k=11: proof {} bytes, setup {}ms, prove {}ms, verify {}ms",
        art.proof_size(), art.timings.setup_ms, art.timings.prove_ms, art.timings.verify_ms);
}

#[test]
fn ipa_step_roundtrip_accepts() {
    let doc = load_vectors();
    let case = &doc["c2_step"][0];
    let w_q = mat_f(&serde_json::from_value(case["w_q"].clone()).unwrap());
    let a_q = mat_f(&serde_json::from_value(case["a_q"].clone()).unwrap());
    let b_q = mat_f(&serde_json::from_value(case["b_q"].clone()).unwrap());
    let x_m = mat_f(&serde_json::from_value(case["x"].clone()).unwrap());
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
    assert_eq!((x_m.len(), x_m[0].len()), (BATCH, D_IN));
    assert_eq!((w_q.len(), w_q[0].len()), (OUT_F, D_IN));
    assert_eq!((a_q.len(), a_q[0].len()), (RANK, D_IN));
    assert_eq!((b_q.len(), b_q[0].len()), (OUT_F, RANK));

    let witness = StepWitness::build(
        &w_q, &a_q, &b_q, &x_m, &d_y, &main, &proj, &lora, &num, &q_fwd, &r_fwd, &y, &db_raw, &db_q,
        &db_r, &da_tmp, &da_raw, &da_q, &da_r, norm_sq,
    );
    let mut instance: Vec<i64> = Vec::new();
    instance.extend(y.iter().flatten().copied());
    instance.extend(db_q.iter().flatten().copied());
    instance.extend(da_q.iter().flatten().copied());
    let inst_f: Vec<F> = instance.iter().map(|v| signed_to_f(*v)).collect();
    let circuit = StepCircuit::new(witness);
    let (ok, art) = ipa_roundtrip(11, &circuit, &[inst_f], OsRng).expect("roundtrip");
    assert!(ok, "composed step IPA proof must verify");
    println!("step k=11 (BATCH={BATCH} D_IN={D_IN} OUT_F={OUT_F} RANK={RANK}): proof {} bytes, setup {}ms, prove {}ms, verify {}ms",
        art.proof_size(), art.timings.setup_ms, art.timings.prove_ms, art.timings.verify_ms);
}

