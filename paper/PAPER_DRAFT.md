# BioZK-Vault: Verifiable Privacy-Preserving Federated Fine-Tuning of Genomic Foundation Models

**Status:** Draft v0.2 (Stage-1 scaffold validated; see repo tests + `benches/demo.py`)
**Target venues:** Nature Methods (primary) / Nature Communications; preprint to bioRxiv + IACR ePrint

---

## Abstract (draft)

Genomic data cannot be pooled across institutions: genomes are immutable identifiers, raw sequence sharing is restricted under GDPR/HIPAA/GINA, and the two dominant privacy mechanisms fail for the exact use case that matters most. Differential privacy destroys rare-variant signal (MAF < 10^-3) — the variants most informative for rare disease and drug-target discovery. Standard federated learning leaks training data through gradient-inversion and membership-inference attacks. And neither mechanism addresses the unasked question of **integrity**: a consortium cannot detect a site that trains on unauthorized, synthetic, or poisoned data, because no one may look at the data.

We present BioZK-Vault, a protocol that separates the two guarantees and composes them: **confidentiality** via pairwise-masked secure aggregation (no individual update is ever visible to the aggregator), and **integrity** via succinct zero-knowledge proofs that each masked update was computed by the specified bounded-SGD procedure from genome blocks bound to a signed, consent-anchored cohort manifest. All training arithmetic is integer fixed-point, so the proven statement matches the executed computation exactly rather than approximately. We instantiate the proven claims for LoRA fine-tuning of frozen genomic foundation models, with a genome-specific 2-bit packing that places 126 bases per BN254 field element. On simulated pan-ancestry silos (1000 Genomes split by super-population), BioZK-Vault recovers X% of the centralized model's rare-variant AUPRC at zero noise addition, blocks poisoning attempts at the aggregation gate, and reduces membership-inference AUC to ~0.5, while verification of each round completes in milliseconds. [Numbers to be filled by EXPERIMENTAL_PROTOCOL.md runs.]

> NOTE: every quantitative claim in the abstract must be regenerated from the benchmark harness before submission; no number ships without a command that produces it.

## 1. Introduction

Three claims structure the paper:

1. **The rare-variant utility gap is real and quantifiable.** DP-based mechanisms trade away exactly the low-MAF signal that rare-disease and pharmacogenomic analyses need (cite: Genome Research 2023 tradeoffs; Bioinformatics 2025 beacon reconstruction; PMC inference-attacks-on-DP). We measure AUPRC-on-rare-variants degradation curves for DP-FedAvg at epsilon in {0.1, 1, 10} and show the gap against a noise-free protocol.
2. **Confidentiality and integrity are orthogonal and both required.** Secure aggregation hides updates but cannot detect poisoning; ZK proofs attest integrity but (contra common framing) do not hide anything on their own. We compose them: masked updates + proof that the mask opened onto an honestly-computed, norm-bounded update derived from committed, consented data.
3. **Proving the *right* thing is what makes it feasible.** We do not prove transformer training. We prove: (a) provenance of inputs (Merkle/Poseidon commitments to packed genome blocks under a signed manifest), (b) exact integer-semantics LoRA fine-tuning steps with norm bound, (c) correct aggregation of the proven updates. The backbone stays frozen and public; embeddings are computed once outside the circuit (or attested via TEE in the v1a configuration).

## 2. Related Work (grounded, with the differentiation table)

| Work | What it proves/guarantees | What it does not do | Our delta |
|---|---|---|---|
| zkFL (IEEE TBD 2024) | Aggregator proves correct aggregation over encrypted updates | No client-side data provenance; no genomic domain; no training-integrity | Provenance + training integrity + genomics |
| zkVFL (IEEE IoT-J 2026) | Client training-integrity proofs (free-riders) | No secure-aggregation composition; no rare-variant utility study | Composition + biology eval |
| zkFL-Health (arXiv 2512.21048) | TEE + Halo2/Nova hybrid for medical FL, aggregation-side proofs | Positioning paper with evaluation plan; no genome-specific circuits, no provenance chain, no pan-ancestry study | Full protocol + real evaluation |
| Kaizen (CCS 2024) / zkPoT line | zk proofs of DNN training (GKR recursion) | Small models only; no FL; no genomics | First zkPoT application to genomic FM LoRA; genome-domain packing |
| SoK: VPFL (eprint 2025/2296) | Systematization of verifiable privacy-preserving FL | — (uses our framing) | We occupy the "provenance + zkPoT + genomics" empty quadrant |
| Clifti-GPT (2026), Tabula (bioRxiv 2025), FedscGen (Genome Biology 2025) | Federated/SMPC fine-tuning of single-cell FMs | No verifiability, no integrity against poisoning | Verifiability + DNA-domain + rare-variant utility |
| Bonawitz et al. CCS 2017 | Pairwise-mask secure aggregation | Trusts all clients' honesty about *what* they computed | We prove the masked values were honestly computed |
| GIA SoK (USENIX Sec 2025); feasibility study (arXiv 2508.19819) | When gradient inversion actually works | — | We adopt their honest threat model: reference-informed SNP reconstruction, adaptive attacks |

**Novelty statement (defensible form):** the first protocol that composes data provenance, zk proof-of-bounded-training, and secure aggregation for genomic foundation models, evaluated on pan-ancestry silo simulation with rare-variant utility as the primary endpoint.

## 3. Threat Model

(as in v2 plan — adversary/guarantee table, plus trust assumptions list: Ed25519 sequencer PKI, masking seed exchange, TEE vendor root where v1a applies; explicit non-goals: post-quantum (BN254 pairing-based), traffic analysis, side channels on TEEs)

## 4. Methods

4.1 **2-bit genome packing** — 126 bases per BN254 element (2^252 < p; fully-packed elements cannot wrap; single range-check). Implemented and roundtrip-tested (`biozk/packing.py`).

4.2 **Provenance layer** — per-block Poseidon2 (spec) / SHA-256 (reference) leaf commitments, domain-separated Merkle tree, Ed25519-signed cohort manifests binding block roots + consent root + site identity. Implemented (`biozk/provenance.py`).

4.3 **Integer-exact bounded LoRA training** — global fixed-point scale S=2^8; forward/grad/update use only multiply, add, floor-divide-by-constant, range-check — each a Halo2-native op. Norm bound proven as a single big-int inner product ||step||^2 <= tau^2 (no square root in circuit). Implemented (`biozk/qlora.py`); toy-scale convergence verified in tests.

4.4 **Masked aggregation** — pairwise antisymmetric PRG masks (scaffold); production instantiation per Bonawitz et al. with dropout handling. Implemented (`biozk/protocol.py`); mask-cancellation property under test.

4.5 **Circuit composition** — three circuits (provenance, training-step, norm-bound) folded per round via a folding scheme (Nova/Sangria family; Plonkish with lookups). See `docs/CIRCUIT_SPEC.md`.

## 5. Experimental Design → `docs/EXPERIMENTAL_PROTOCOL.md`

Silos by 1000G super-population; holdout ancestry never trained. Baselines: centralized, FedAvg, DP-FedAvg (eps in {0.1,1,10}), TEE-only. Metrics: rare-variant AUPRC (MAF<10^-3 bin), MIA AUC, reference-informed SNP reconstruction, poisoning TPR/FPR with CIs, prover time/memory (MSM/NTT split per ZKProphet).

## 6. Figures Plan → `paper/FIGURES.md`

## 7. Limitations (honest section — pre-empt reviewers)

- v1a trusts TEE vendor root for training execution; v1b (proof-inside-training) reduces trust incrementally, not to zero.
- Pairing-based proofs are not post-quantum.
- Pan-ancestry claims are from simulated silos on public data; no real multi-hospital deployment.
- Biomedical findings from this pipeline are hypothesis-generating triage, not clinical evidence.

## References (submission list, verified during research)

- Abbaszadeh, Pappas, Katz, Papadopoulos. *Zero-Knowledge Proofs of Training for Deep Neural Networks (Kaizen).* CCS 2024. https://dl.acm.org/doi/10.1145/3658644.3670316
- *Founding Zero-Knowledge Proof of Training on Optimum Vicinity.* CCS 2025. https://dl.acm.org/doi/10.1145/3719027.3744862
- *SoK: Verifiable Integrity Claims for Privacy-Preserving Federated Learning.* eprint 2025/2296. https://eprint.iacr.org/2025/2296.pdf
- Wang et al. *zkFL: Zero-Knowledge Proof-based Gradient Aggregation for Federated Learning.* IEEE TBD. https://arxiv.org/abs/2310.02554
- *zkFL-Health: Blockchain-Enabled Zero-Knowledge Federated Learning for Medical AI Privacy.* arXiv 2512.21048. https://arxiv.org/html/2512.21048
- *Clifti-GPT: privacy-preserving federated fine-tuning ... of foundation models on clinical single-cell data.* https://pmc.ncbi.nlm.nih.gov/articles/PMC13445909/
- *Tabula: privacy-preserving predictive foundation model of single-cell transcriptomics with federated learning.* bioRxiv 2025. https://www.biorxiv.org/content/10.1101/2025.01.06.631427v1.full
- Arc Institute. *Genome modelling and design across all domains of life with Evo 2.* Nature 2026. https://www.nature.com/articles/s41586-026-10176-5
- Cui et al. *scGPT.* Nature Methods 2024. https://www.nature.com/articles/s41592-024-02201-0
- Carletti et al. *SoK: Gradient Inversion Attacks in Federated Learning.* USENIX Security 2025. https://www.usenix.org/system/files/usenixsecurity25-carletti.pdf
- *From Research to Reality: Feasibility of Gradient Inversion Attacks in Federated Learning.* arXiv 2508.19819. https://arxiv.org/html/2508.19819v1
- *Securing Genomic Data Against Inference Attacks in Federated Learning Environments.* arXiv 2505.07188. https://arxiv.org/html/2505.07188v1
- *Beacon Reconstruction Attack ... using summary statistics.* Bioinformatics 2025. https://academic.oup.com/bioinformatics/article/41/6/btaf273/8137839
- *Enabling tradeoffs in privacy and utility in genomic data Beacons and summary statistics.* Genome Research 2023. https://genome.cshlp.org/content/33/7/1113
- Bonawitz et al. *Practical Secure Aggregation for Privacy-Preserving Machine Learning.* CCS 2017. https://dl.acm.org/doi/10.1145/3133956.3133982
- Kothapalli, Setty. *HyperNova.* CRYPTO 2024. https://link.springer.com/chapter/10.1007/978-3-031-68403-6_11
- Setty et al. *Nova.* https://github.com/microsoft/Nova
- *ZKProphet: Understanding Performance of Zero-Knowledge Proofs on GPUs.* arXiv 2509.22684. https://arxiv.org/html/2509.22684v1
- Peng et al. *A Survey of ZKP-based Verifiable Machine Learning.* arXiv 2502.18535. https://arxiv.org/abs/2502.18535
