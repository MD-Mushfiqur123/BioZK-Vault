"""Stage 3: experimental harness for the BioZK-Vault paper.

Modules:
- data:      siloed genotype panels (synthetic; optional IGSR VCF loader)
- rarity:    MAF binning and rank-based AUPRC/AUROC endpoints (numpy only)
- attacks:   MIA, reference-informed SNP reconstruction, poisoning arms
- harness:   the five privacy/integrity arms from docs/EXPERIMENTAL_PROTOCOL.md
- run_experiments: CLI entry point (`python -m experiments.run_experiments --smoke`)
"""

from . import data, rarity, attacks, harness  # noqa: F401
