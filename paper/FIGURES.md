# Figures Plan

## Figure 1 — System overview
Three silos (ancestry-colored) -> per-site provenance (manifest + Merkle) -> integer-exact bounded LoRA -> masked updates + folded proof -> aggregator with integrity gate -> global model. Inset: threat-model guarantee table.

## Figure 2 — Systems benchmark
(a) Constraint counts: BioZK integer circuits vs EZKL float32 baseline, log scale, per module (C1/C2/C3).
(b) Prover time breakdown MSM/NTT/witness (stacked bars; cf. ZKProphet 2025).
(c) Memory footprint per hardware tier (24 GB / 96 GB / CPU).
(d) Verify time per round.

## Figure 3 — Privacy under attack
(a) MIA AUC: FedAvg vs DP-FedAvg (eps 0.1/1/10) vs TEE-only vs BioZK, with 95% CIs.
(b) Reference-informed SNP reconstruction accuracy vs informed Bayes baseline.
(c) Adaptive (prior-based) attack panel.

## Figure 4 — Pan-ancestry rare-variant utility
(a) AUPRC (rare bin, MAF<1e-3): single-silo vs pan-ancestry vs centralized upper bound; DP curves overlaid showing the noise-induced collapse.
(b) AMR holdout replication.
(c) Manhattan + saliency overlay for top loci (Paper B).

## Figure 5 — Biological concordance (Paper B)
GTEx eQTL colocalization + CELLxGENE cell-type specificity + GSEA for discovered loci.

## Figure 6 — Structural triage (Paper B, supplementary-flagged)
ESMFold WT/mutant, ddG distribution, docking subset, MD stability summary. Framed as hypothesis-generating triage.

---

Every panel carries a seed manifest and a producing command from `benches/`.
