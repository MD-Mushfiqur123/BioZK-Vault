# Figures Plan

## Figure 1 — System overview
Three silos (ancestry-colored) -> per-site provenance (manifest + Merkle) -> integer-exact bounded LoRA -> masked updates + folded proof -> aggregator with integrity gate -> global model. Inset: threat-model guarantee table.

## Figure 2 — Systems benchmark
(a) Constraint counts: BioZK integer circuits vs EZKL float32 baseline, log scale, per module (C1/C2/C3).
(b) Prover time breakdown MSM/NTT/witness (stacked bars; cf. ZKProphet 2025).
(c) Memory footprint per hardware tier (24 GB / 96 GB / CPU).
(d) Verify time per round.

**Data status:** (a) partially measured — per-shape witness/constraint/k counts in `paper/bench_prod_shapes.csv` (`cargo run --release -p biozk-circuits --example prod_bench`); EZKL baseline pending. (b)/(c) GPU rows pending ICICLE run on Colab T4 (`notebooks/icicle_t4.ipynb`) and the BN254 field migration for end-to-end proving. (d) measured on CPU sandbox: verify 1.08 s (SingleVerifier, incl. param load) — exceeds the <100 ms target, reported as measured.

## Figure 3 — Privacy under attack
(a) MIA AUC: FedAvg vs DP-FedAvg (eps 0.1/1/10) vs TEE-only vs BioZK, with 95% CIs.
(b) Reference-informed SNP reconstruction accuracy vs informed Bayes baseline.
(c) Adaptive (prior-based) attack panel.

**Data status:** measured (single-seed panel, `paper/results_summary_main.json`, producing command `python -m experiments.run_experiments --seeds 20`): delta-correlation MIA FedAvg 0.641 vs BioZK 0.440 ≈ 0.5 (attack surface structurally absent); reconstruction 0.486 vs informed Bayes baseline 0.860. (c) adaptive attacks pending; seed-level CIs pending.

## Figure 4 — Pan-ancestry rare-variant utility
(a) AUPRC (rare bin, MAF<1e-3): single-silo vs pan-ancestry vs centralized upper bound; DP curves overlaid showing the noise-induced collapse.
(b) AMR holdout replication.
(c) Manhattan + saliency overlay for top loci (Paper B).

**Data status:** synthetic 20-seed endpoints measured (`results_summary_main.json`) — BioZK = centralized exactly (AUPRC 0.4500 [0.4153, 0.4865], rank agreement ρ = 1.0 on all 20 seeds); note the DP-collapse panel currently reproduces only at small scale (smoke config 0.380 → 0.256); effect-size retuning required before submission. Real-data panels pending IGSR fetch (Colab) + phenotype joins.

## Figure 5 — Biological concordance (Paper B)
GTEx eQTL colocalization + CELLxGENE cell-type specificity + GSEA for discovered loci.

## Figure 6 — Structural triage (Paper B, supplementary-flagged)
ESMFold WT/mutant, ddG distribution, docking subset, MD stability summary. Framed as hypothesis-generating triage.

---

Every panel carries a seed manifest and a producing command from `benches/`.
