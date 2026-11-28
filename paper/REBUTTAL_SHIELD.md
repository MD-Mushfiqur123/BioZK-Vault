# Rebuttal Shield (evidence-backed)

Prepared from the 2025-2026 literature sweep. Each entry: the attack question, the grounded answer, and the citation to hold up.

## R1. "ZK proofs don't provide privacy; your privacy claims are wrong."

**Answer:** Correct — and our design agrees with you. Privacy comes from pairwise-masked secure aggregation (Bonawitz et al., CCS 2017); the ZK layer proves *integrity of the masked computation* (provenance + bounded training). Table 1 separates adversary classes and guarantees. We never claim ZK hides gradients; we claim the protocol leaves no plaintext gradient for inversion attacks to consume, and prove what was computed. (Cite: SoK eprint 2025/2296 — which systematizes exactly this composition.)

## R2. "Training proofs are infeasible; Kaizen only handles tiny models."

**Answer:** We do not prove transformer training. The proven statement covers (a) input provenance, (b) integer-exact LoRA update steps, (c) norm bound. The LoRA path is batch*(d_in*rank) integer products per step (~10^5 for our instantiation), versus 10^9+ for backbone training. Proof-of-training of exact integer LoRA steps is feasible today: Kaizen (CCS 2024) proved full GD iterations for DNNs; the 2025 optimum-vicinity zkPoT reduces statement size up to 246x. We report measured prover times per step rather than projections.

## R3. "Your gradient-inversion threat model is exaggerated; 2025 work shows GIA is often impractical."

**Answer:** We adopt the USENIX Security 2025 SoK and the feasibility analysis (arXiv 2508.19819) as our standard: reference-informed SNP reconstruction with population AF priors, adaptive attacks, batch-size sensitivity — not the naive DLG demo. Our headline privacy number is MIA AUC + reference-informed reconstruction vs the informed Bayes baseline, with CIs.

## R4. "Federated fine-tuning of single-cell foundation models already exists (Clifti-GPT, Tabula, FedscGen)."

**Answer:** Yes, and we cite all three as the closest prior art. None provides verifiability or integrity: a site can train on arbitrary data undetected. That is our contribution axis — provenance + proof-of-bounded-training + DNA-domain (not scRNA) pan-ancestry evaluation with rare-variant utility as the primary endpoint.

## R5. "Your 2-bit packing '100x fewer constraints' is hand-waving."

**Answer:** We no longer claim a blanket 100x. Packing guarantees (i) no field overflow (2^252 < p — verified; a naive 254-bit pack silently wraps for top lanes 0b11), (ii) lane extraction and k-mer mapping become single lookups, (iii) all training arithmetic is integer fixed-point with constant divisors. We report measured constraint counts per module in the benchmark section and compare against an ONNX-exported float32 circuit through EZKL as the baseline.

## R6. "Why a blockchain?"

**Answer:** It is not load-bearing. Stage 1 uses an append-only, hash-chained log (verifiable data structure); a consortium chain is an optional deployment choice, not a scientific claim. All Shapley/attribution economics are out of scope for the method paper.

## R7. "Simulated silos from public data — is this real?"

**Answer:** The silo structure (ancestry-stratified 1000G, site-stratified TCGA) is the standard evaluation methodology for federated genomics given that no cross-institution raw-data study is legal at scale; we state this limitation explicitly. AMR-silo holdout provides external replication. A real multi-site deployment is future work requiring IRB/DTA, which no computational methods paper can produce unilaterally.

## R8. "Int8 quantization changes the biology."

**Answer:** We quantify the gap: centralized float32 vs our integer-exact pipeline on every endpoint (delta AUPRC reported with CIs). Integer-exactness is a feature: the proven computation is the executed computation, bit for bit — the trust gap between model card and proof is zero.

## R9. "Verifier hardware / hospital deployability."

**Answer:** Proving requires one GPU-class machine per site (hardware-tier table in benchmarks); verification is constant-size proofs, ms-scale, laptop CPU. Per ZKProphet (2025), NTT is the post-MSM bottleneck; our prover budgeting targets exactly that.

## R10. "Wet-lab validation?"

**Answer:** This is a methods paper (Nature Methods target): computational validation triage (external cohort replication, eQTL/colocalization concordance, structural triage) with explicit hypothesis-generating framing. No therapeutic claims are made.

## R11. "Your norm gate misses most poisoning strategies — so what does the ZK layer buy?"

**Answer:** The claim is precise and we state it exactly: the ZK layer makes the norm bound *sound* — no client can present an update whose proved norm differs from the one it computed, and every accepted update satisfies ‖step‖² ≤ τ². Measured honestly (20-seed run, `results_summary_main.json`): gradient scaling is increasingly detectable with scale (detector AUC 0.62 at 2× → 0.94 at 64× of an honest-median update); norm-plausible strategies (label-flip, calibrated backdoor, honest-RMS synthetic payloads) are indistinguishable by norm alone (AUC ≈ 0.48) and are reported as norm-gate-orthogonal, not hidden. This mirrors the security community's consensus that norm bounding is necessary but not sufficient; our contribution is removing the *trust* in the reported norm, and the paper claims nothing further. Complementary defenses are cited as required and listed as future work.

## R12. "Your DP baseline doesn't degrade at paper scale — is DP even doing anything?"

**Answer:** At the tested paper-scale effect sizes, DP-FedAvg AUPRC is statistically indistinguishable from the noise-free arms (overlapping CIs) — we say so plainly in §6.1 rather than fitting a story. The expected collapse reproduces in the small-scale configuration (0.380 → 0.256 at ε=10). The honest conclusion is that the synthetic panel's effect sizes are too weak to expose the DP/noise trade-off at head width 512; establishing the degradation curve is a stated open item, and the real-data phenotype joins (IGSR) are the intended replacement for synthetic effect tuning.
