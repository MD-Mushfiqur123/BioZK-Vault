//! Real IPA proof roundtrips (Pallas curve, Blake2b transcripts).
//!
//! MockProver only checks constraint satisfaction on the dev table; this
//! module exercises the actual halo2 PLONK prover and verifier with the
//! inner-product-argument polynomial commitment, producing serialized
//! proofs — the artifact the aggregation layer and the future on-chain
//! verifier consume. Timings are captured for the Stage-2 systems
//! benchmarks (paper Figure 2).

use std::time::Instant;

use halo2_proofs::{
    plonk::{create_proof, keygen_pk, keygen_vk, verify_proof, Circuit, Error, SingleVerifier},
    poly::commitment::Params,
    transcript::{Blake2bRead, Blake2bWrite, Challenge255},
};
use pasta_curves::pallas;
use rand_core::RngCore;

use crate::F;

pub type Curve = pallas::Affine;

#[derive(Clone, Copy, Debug)]
pub struct ProofTimings {
    pub setup_ms: u128,
    pub prove_ms: u128,
    pub verify_ms: u128,
}

#[derive(Clone, Debug)]
pub struct ProofArtifacts {
    pub proof: Vec<u8>,
    pub instances: Vec<Vec<F>>,
    pub timings: ProofTimings,
}

impl ProofArtifacts {
    pub fn proof_size(&self) -> usize {
        self.proof.len()
    }
}

/// Full lifecycle for one circuit: params + keygen, prove, serialize,
/// verify with the independent `SingleVerifier` strategy.
pub fn ipa_roundtrip<C: Circuit<F>>(
    k: u32,
    circuit: &C,
    instances: &[Vec<F>],
    rng: impl RngCore,
) -> Result<(bool, ProofArtifacts), Error> {
    let params: Params<Curve> = Params::new(k);
    let start = Instant::now();
    let vk = keygen_vk(&params, circuit)?;
    let pk = keygen_pk(&params, vk.clone(), circuit)?;
    let setup_ms = start.elapsed().as_millis();

    let inst: Vec<&[F]> = instances.iter().map(|v| v.as_slice()).collect();
    let inst_ref: &[&[F]] = inst.as_slice();

    let start = Instant::now();
    let mut transcript = Blake2bWrite::<_, Curve, Challenge255<_>>::init(vec![]);
    create_proof(&params, &pk, std::slice::from_ref(circuit), &[inst_ref], rng, &mut transcript)?;
    let proof = transcript.finalize();
    let prove_ms = start.elapsed().as_millis();

    let start = Instant::now();
    let mut read = Blake2bRead::<_, Curve, Challenge255<_>>::init(&proof[..]);
    let strategy = SingleVerifier::new(&params);
    let verify_ok = verify_proof(&params, &vk, strategy, &[inst_ref], &mut read).is_ok();
    let verify_ms = start.elapsed().as_millis();

    Ok((
        verify_ok,
        ProofArtifacts {
            proof,
            instances: instances.to_vec(),
            timings: ProofTimings { setup_ms, prove_ms, verify_ms },
        },
    ))
}
