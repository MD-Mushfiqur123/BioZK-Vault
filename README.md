# BioZK-Vault

Verifiable, privacy-preserving federated fine-tuning of genomic foundation
models. Stage 1 reference implementation (integer-exact, auditable
semantics), Stage 2 Halo2 circuits, and the Stage 3 experimental harness.

## Quickstart

```bash
pip install numpy cryptography pytest
python -m pytest tests/ -q          # 40 tests (reference + experiments)
PYTHONPATH=. python benches/demo.py # end-to-end: 3 silos, provenance, masked agg, attacks
python -m experiments.run_experiments --smoke  # five-arm federated harness
python -m experiments.run_experiments --seeds 20  # paper-config run
python -m experiments.run_igsr --fetch        # real-data run (networked machine; see docstring)

cd circuits && cargo test           # unit + cross-check + IPA roundtrip + production shape
cd circuits && cargo test --test ipa_roundtrip -- --nocapture  # real prover roundtrips
```

## Layout

- `biozk/packing.py` — 2-bit DNA -> BN254 field elements (126 bases/element; 2^252 < p), k-mer tokens, SNV encoding
- `biozk/provenance.py` — domain-separated Merkle commitments, Ed25519-signed cohort manifests
- `biozk/qlora.py` — integer fixed-point LoRA (scale S=2^8), bounded SGD (||step||^2 <= tau^2, no sqrt)
- `biozk/protocol.py` — pairwise-masked aggregation + integrity gates (signature / inclusion / norm bound)
- `circuits/` — Rust workspace: Halo2 (pallas, zcash halo2_proofs 0.3.5) circuits C0/C2-gadgets/C3 with MockProver cross-checks against Python-exported vectors; arena prover with real IPA roundtrips (`src/proofs.rs`), shape-parameterized production C2 (`src/step.rs`), Sangria-style relaxed-R1CS folding PoC (`src/folding.rs`), optional ICICLE GPU benching (`src/gpu.rs`, feature `icicle`)
- `experiments/` — five-arm harness (centralized / FedAvg / DP-FedAvg / TEE / BioZK-Vault), MIA (loss-drop + per-client delta-correlation) + reference-informed reconstruction + 4 poisoning strategies with norm-gate detection AUC/TPR, AUPRC/AUROC endpoints in pure numpy; `run_igsr.py` runs the same protocol on real 1000 Genomes VCFs (explicit `--fetch`, never implicit)
- `notebooks/icicle_t4.ipynb` — Colab runbook for the ICICLE GPU-prover benchmarks on a T4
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
- [x] Stage 2 (advanced): real IPA prover roundtrips (5 accept/reject cases, step circuit at k=11), arena 16-bit range checks via dual 8-bit lookups, Sangria-style folding/IVC PoC (4 tests incl. 8-step quadratic IVC chain), production-shape C2 (batch 4 / in 16 / out 8 / rank 4, 4776 vars, k=14), ICICLE GPU engine (feature-gated; v3 is BN254-only — end-to-end GPU proving needs the planned field migration, `notebooks/icicle_t4.ipynb` for Colab)
- [x] Stage 3 (core): five-arm experimental harness with privacy/integrity attacks and rare-bin AUPRC endpoints; synthetic panels + optional IGSR VCF loader
- [x] Stage 3 (synthetic full run): 20-seed paper config (`python -m experiments.run_experiments --seeds 20` -> `paper/results_summary_main.json`); fedavg delta-correlation MIA AUC 0.64 vs biozk 0.44 (~0.5, attack surface structurally absent); norm-gate detection of gradient scaling rises with scale (AUC 0.62@2x -> 0.94@64x) while norm-plausible poisoning (label-flip/backdoor/synthetic) is honestly reported as norm-gate-orthogonal (AUC ~0.48)
- [ ] Stage 3 (real data): IGSR/TCGA runs — CLI ready (`python -m experiments.run_igsr`, explicit `--fetch`), needs a networked machine for the IGSR download and phenotype joins for labelled endpoints
- [x] Stage 4 (manuscript draft v0.3): measured numbers integrated into `paper/PAPER_DRAFT.md` (§6 Results: utility preservation, privacy panel, norm-gate operating curve, circuit benchmarks), per-panel data status in `paper/FIGURES.md`, measured-results rebuttal entries in `paper/REBUTTAL_SHIELD.md`; remaining before submission: seed-level privacy CIs, DP effect-size retuning, IGSR/phenotype real-data runs, ICICLE GPU rows
- [ ] Stage 5 (submission): preprint (bioRxiv + IACR ePrint) and venue submission per `paper/PAPER_DRAFT.md`
