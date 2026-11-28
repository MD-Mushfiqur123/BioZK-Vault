# Circuit Spec: BioZK Plonkish Layout (Halo2, BN254)

Stage-2 implementation target. The reference Python semantics in
`biozk/` are the normative definition; this document maps each
operation to gates and lookups. Constraint-count estimates are included
per module and must be re-measured once the circuits compile.

## Implementation status (Stage 2, `circuits/biozk-circuits`)

- **Field:** `pallas::Scalar` (Fq = 2^254.02-class prime,
  0x40000000000000000000000000000000224698fc0994a8dd8c46eb2100000001)
  with zcash `halo2_proofs 0.3.5` from crates.io. All gadgets are
  field-agnostic and only require the scalar field to exceed 2^252;
  swapping to BN254 (pse fork + halo2curves) is a backend change, not a
  circuit redesign.
  NOTE: the Poseidon2 parameters are pinned to this exact modulus — read
  back from the crate, not assumed from literature.
- **Implemented and MockProver-verified against Python-exported
  vectors** (`tools/export_vectors.py` ->
  `circuits/biozk-circuits/vectors/vectors.json`, tests in
  `circuits/biozk-circuits/tests/cross_check.rs`):
  - C0 lane decomposition (`lane.rs`): 126-base chain, digit lookup,
    strict-bound closure, instance binding; rejects elements >= 4^126.
  - C2 gadgets (`divclip.rs` over the single-column constraint arena
    `arena.rs`): floor-division by constant (Python `//` semantics) and
    symmetric clip with a two-sided indicator; composed tiny training
    step (`step.rs`, D_IN=4, OUT_F=3, RANK=2, BATCH=2) proving forward,
    gradients, quantized updates, and the norm bound end-to-end.
  - C3 norm bound (`norm.rs`): signed decomposition, 16-bit limbs,
    running sum, 3-limb final decomposition equivalent to total < 2^40.
  - C1 provenance circuit (`c1.rs` + software `poseidon2.rs`): Poseidon2
    (t=5, alpha=5, R_F=8, R_P=60, M_E = circ(2,1,1,1,1), M_I = diag + J)
    Merkle inclusion over the circuit field — 2 leaf-sponge absorbs + 3
    node hashes with path-bit selection, one selector per round, round
    constants embedded as gate constants from frozen
    `vectors/poseidon2_params.json` (transparent SHA-256 counter
    derivation in `tools/gen_poseidon2_params.py`), public root bound to
    the instance column; rejects forged roots, flipped path bits, and
    tampered siblings. Python reference: `biozk.poseidon2`.
- **Not yet implemented:** folding/IVC (Nova/Sangria), ICICLE GPU
  prover, production-shape C2, real IPA proof roundtrip (currently
  MockProver only), in-circuit Ed25519 manifest verification
  (documented C1 deviation: signature stays outside the circuit; the
  circuit proves knowledge of the leaf preimage whose root appears in
  the signed manifest).

## C0 — Packing & Range Constraint

- Advice columns: 126 packed bases per row? No — one field element per
  cell; 2-bit lane extraction via lookup table `T2bit` with 4 rows
  (00,01,10,11) x lane position handled by shifts done as multiplications
  by precomputed powers of 4 (constants, free).
- Constraint: element < p is guaranteed by construction (max value
  2^252 - 1 < p), so the only range check is on lane extraction outputs
  (0..3) — one lookup per extracted base pair.
- k-mer tokenization: LUT over 4^k rows (k <= 12 keeps table <= 16.7M
  rows; beyond that, decompose into two lookups of k/2 and a
  multiplication).

## C1 — Provenance

- Poseidon2 (BN254, rate 4, capacity 1) instances replace SHA-256:
  leaf = H(domain_sep || site_id_f || block_index || elements...),
  Merkle node = H("node" || left || right).
- Per block of B elements: ~B/4 + log2(B) rounds x ~8 constraints/round.
- Ed25519 signature verification is kept OUTSIDE the circuit; the
  circuit proves knowledge of the manifest preimage whose public
  Poseidon commitment appears in the signed manifest. (Documented
  deviation from the naive "prove the signature" design — 6-8x cheaper.)

## C2 — Training Step (per SGD step, folded)

- Inputs (advice): x_q rows (batch x d_in), d_y rows, W_q/A_q/B_q
  committed once per round.
- Main products: batch * (d_in + rank) int products with accumulation;
  floor division by S and S^2 implemented via quotient+remainder
  decomposition constraints (x = q*divisor + r, r < divisor range
  check).
- Saturation clips: min/max selection via 3-term lookup or boolean
  decomposition.
- Estimated cost driver: batch * (d_in * rank) for the LoRA path.
  Example: batch 256, d_in 64, rank 8 -> ~131k mults -> well within a
  2^20-gate circuit.

## C3 — Norm Bound

- Single accumulation row: sum of squares of all update entries as
  big-int limbs; inequality ||step||^2 <= tau^2 via limb-wise
  borrow-chain comparison (standard Bulletproof-style range
  decomposition into 16-bit limbs with 1 lookup per limb).

## Composition

- One folding step (Sangria-style Plonkish folding) per training step
  within a round; rounds accumulate via Nova-style IVC across the
  federation loop.
- Final proof compressed once with a PLONKish compressor for on-chain /
  log verification.
- Target: constant-size final proof; verifier time O(1) (ms-scale).

## Prover budget (per ZKProphet 2025 findings)

- After ICICLE-grade MSM acceleration, NTT dominates; budget
  accordingly: design for 2^22-2^24 domain sizes, keep witness
  generation off the critical path (it is serial in Halo2).
- 96-GB-class GPU: full proving tree resident; no PCIe round-trips in
  the steady state.
