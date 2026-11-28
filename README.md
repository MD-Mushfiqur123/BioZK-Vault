# BioZK-Vault

Verifiable, privacy-preserving federated fine-tuning of genomic foundation
models. Stage 1 reference implementation: the integer-exact, auditable
semantics that the Stage-2 Halo2 circuits prove.

## Quickstart

```bash
pip install numpy cryptography pytest
python -m pytest tests/ -q          # 21 tests
PYTHONPATH=. python benches/demo.py # end-to-end: 3 silos, provenance, masked agg, attacks
```

## Layout

- `biozk/packing.py` — 2-bit DNA -> BN254 field elements (126 bases/element; 2^252 < p), k-mer tokens, SNV encoding
- `biozk/provenance.py` — domain-separated Merkle commitments, Ed25519-signed cohort manifests
- `biozk/qlora.py` — integer fixed-point LoRA (scale S=2^8), bounded SGD (||step||^2 <= tau^2, no sqrt)
- `biozk/protocol.py` — pairwise-masked aggregation + integrity gates (signature / inclusion / norm bound)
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

- Stage 2: Halo2 circuits (C0-C3) + folding; ICICLE-backed prover
- Stage 3: 1000G/TCGA silo experiments per `docs/EXPERIMENTAL_PROTOCOL.md`
- Stage 4: manuscript finalization per `paper/PAPER_DRAFT.md`
