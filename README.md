# BioZK-Vault

Verifiable, privacy-preserving federated fine-tuning of genomic foundation
models. Stage 1 reference implementation (integer-exact, auditable
semantics), Stage 2 Halo2 circuits, and the Stage 3 experimental harness.

## Quickstart

```bash
pip install numpy cryptography pytest
python -m pytest tests/ -q          # 33 tests (reference + experiments)
PYTHONPATH=. python benches/demo.py # end-to-end: 3 silos, provenance, masked agg, attacks
python -m experiments.run_experiments --smoke  # five-arm federated harness

cd circuits && cargo test           # 6 cross-checks: circuits == Python vectors
```

## Layout

- `biozk/packing.py` — 2-bit DNA -> BN254 field elements (126 bases/element; 2^252 < p), k-mer tokens, SNV encoding
- `biozk/provenance.py` — domain-separated Merkle commitments, Ed25519-signed cohort manifests
- `biozk/qlora.py` — integer fixed-point LoRA (scale S=2^8), bounded SGD (||step||^2 <= tau^2, no sqrt)
- `biozk/protocol.py` — pairwise-masked aggregation + integrity gates (signature / inclusion / norm bound)
- `circuits/` — Rust workspace: Halo2 (pallas, zcash halo2_proofs 0.3.5) circuits C0/C2-gadgets/C3 with MockProver cross-checks against Python-exported vectors
- `experiments/` — five-arm harness (centralized / FedAvg / DP-FedAvg / TEE / BioZK-Vault), MIA + reference-informed reconstruction + 4 poisoning strategies, AUPRC/AUROC endpoints in pure numpy
- `tools/export_vectors.py` — integer-exact Python -> JSON test vectors for the circuits
- `docs/CIRCUIT_SPEC.md` — Plonkish gate/lookup layout for the Stage-2 circuits
- `docs/EXPERIMENTAL_PROTOCOL.md` — pre-registered evaluation design
- `paper/PAPER_DRAFT.md`, `paper/FIGURES.md`, `paper/REBUTTAL_SHIELD.md` — manuscript artifacts

## Design invariants

1. Every numeric op is integer-exact (multiply, add, floor-divide-by-constant,
   range-check) so circuit == execution.
2. 126 bases per field element: fully-packed 254-bit elements can exceed the
   BN254 base-field prime and silently wrap; 252 bits cannot.
3. Confidentiality (secure aggregation) and integrity (zk proofs) are separate
   layers; the paper never conflates them.

## Roadmap

- [x] Stage 1: reference implementation (packing, provenance, bounded LoRA, masked aggregation)
- [x] Stage 2 (core): C0 lane decomposition, C1 Poseidon2 provenance circuit (field-Merkle inclusion), C2 floor-div/clip gadgets + composed training step, C3 norm bound — all MockProver-verified against Python vectors (pallas field; BN254 swap is a backend change)
- [x] Stage 3 (core): five-arm experimental harness with privacy/integrity attacks and rare-bin AUPRC endpoints; synthetic panels + optional IGSR VCF loader
- [ ] Stage 2 (remaining): folding/IVC (Nova/Sangria), ICICLE GPU prover, production-shape C2, real IPA proof roundtrip
- [ ] Stage 3 (full): 1000G/TCGA real-data runs per `docs/EXPERIMENTAL_PROTOCOL.md`, paper-scale seeds
- [ ] Stage 4: manuscript finalization per `paper/PAPER_DRAFT.md`
