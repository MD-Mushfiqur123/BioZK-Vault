"""Siloed genotype data: synthetic pan-ancestry panels and an optional
IGSR / 1000 Genomes Phase 3 VCF loader.

The synthetic generator is the default for the smoke and main runs: it
creates five ancestry silos with population-specific allele frequencies,
a rare-causal-variant disease model, and an AMR holdout exactly as in
docs/EXPERIMENTAL_PROTOCOL.md. Real-data loading is provided for the
full paper runs (network fetch is explicit and cached, never implicit).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gzip

import numpy as np

# 1000 Genomes Phase 3 populations grouped by super-population.
SUPERPOPULATIONS: dict[str, list[str]] = {
    "EUR": ["CEU", "FIN", "GBR", "TSI", "IBS"],
    "EAS": ["CHB", "JPT", "CHS", "KHV", "CDX"],
    "SAS": ["GIH", "PJL", "BEB", "STU", "ITU"],
    "AFR": ["YRI", "LWK", "GWD", "MSL", "ESN", "ACB", "ASW"],
    "AMR": ["MXL", "PUR", "CLB", "PEL"],
}

# AMR is the external-cohort replication holdout: never used in training.
HOLDOUT_SILO = "AMR"

COMMON_BIN = "common"      # MAF >= 0.05
LOWFREQ_BIN = "lowfreq"    # 1e-3 <= MAF < 0.05
RARE_BIN = "rare"          # MAF < 1e-3


@dataclass
class Silo:
    name: str
    X: np.ndarray                 # (n_samples, n_variants) genotype dosage in {0,1,2}
    maf: np.ndarray               # (n_variants,) population MAF used to generate
    labels: np.ndarray            # (n_samples,) binary phenotype
    causal: np.ndarray            # (n_causal,) indices of causal variants
    populations: list[str] = field(default_factory=list)


@dataclass
class Panel:
    silos: dict[str, Silo]
    variant_maf: np.ndarray
    causal: np.ndarray
    effect: np.ndarray

    @property
    def train_silos(self) -> list[str]:
        return [s for s in self.silos if s != HOLDOUT_SILO]

    @property
    def holdout(self) -> Silo:
        return self.silos[HOLDOUT_SILO]


def maf_bins(maf: np.ndarray) -> np.ndarray:
    """MAF bins: rare < 1e-3 <= lowfreq < 0.05 <= common."""
    out = np.full(maf.shape, COMMON_BIN, dtype=object)
    out[maf < 0.05] = LOWFREQ_BIN
    out[maf < 1e-3] = RARE_BIN
    return out


def synthetic_panel(
    samples_per_silo: int,
    n_variants: int = 2000,
    n_causal_rare: int = 20,
    seed: int = 0,
    head_features: int | None = None,
) -> Panel:
    """Five-ancestry synthetic panel with a rare-variant disease model.

    Allele frequencies: ~55% common (U(0.05, 0.5)), ~35% low-frequency
    (U(1e-3, 0.05)), ~10% rare (U(1e-4, 1e-3)); each silo gets a
    population-specific frequency jitter so no variant is equally common
    everywhere. Causal variants are drawn only from the rare bin, with
    population-skewed penetrance (the pan-ancestry discovery signal).

    `head_features` restricts the LoRA head (and thus the variant-ranking
    endpoint) to the first N variants; causal variants are then drawn from
    that window so every causal variant is rankable by the head.
    """
    rng = np.random.default_rng(seed)
    n_silos = len(SUPERPOPULATIONS)

    kind = rng.choice(
        ["common", "lowfreq", "rare"], size=n_variants, p=[0.55, 0.35, 0.10]
    )
    maf = np.where(
        kind == "common", rng.uniform(0.05, 0.5, n_variants),
        np.where(kind == "lowfreq", rng.uniform(1e-3, 0.05, n_variants),
                 rng.uniform(1e-4, 1e-3, n_variants)),
    )

    rare_idx = np.flatnonzero(kind == "rare")
    if head_features is not None:
        rare_idx = rare_idx[rare_idx < head_features]
    causal = rng.choice(rare_idx, size=min(n_causal_rare, len(rare_idx)), replace=False)
    effect = rng.normal(0, 1.0, len(causal)) + 1.5

    # Population-specific frequency jitter (logit space, per silo).
    jitter = rng.normal(0, 0.35, (n_silos, n_variants))

    silos: dict[str, Silo] = {}
    for si, (name, pops) in enumerate(SUPERPOPULATIONS.items()):
        p = np.clip(maf * np.exp(jitter[si]), 1e-6, 0.5)
        X = rng.binomial(2, p[None, :], size=(samples_per_silo, n_variants))

        g = X[:, causal].astype(np.float64) / 2.0
        beta = effect * np.exp(0.5 * jitter[si, causal])
        risk = g @ beta + rng.normal(0, 0.5, samples_per_silo)
        labels = (risk > np.quantile(risk, 0.8)).astype(np.int64)

        silos[name] = Silo(
            name=name,
            X=X.astype(np.int64),
            maf=p,
            labels=labels,
            causal=causal,
            populations=list(pops),
        )
    return Panel(silos=silos, variant_maf=maf, causal=causal, effect=effect)


def load_igsr_vcf(vcf_path: str, panel_path: str, cache_dir: str = "data/cache") -> Panel:
    """Load a real 1000 Genomes chromosome VCF into a Panel.

    `vcf_path` may be a local file; the IGSR site URLs are documented but
    never fetched implicitly. `panel_path` is the integrated_call_samples
    panel file mapping sample -> population. Genotypes are dosage-encoded;
    variants with any missing genotype are dropped. .gz inputs are
    transparently decompressed.
    """
    pops: dict[str, str] = {}
    with open(panel_path, encoding="utf-8") as fh:
        for line in fh:
            if (line.startswith(("#", "panel", "sample")) or not line.strip()):
                continue
            parts = line.split()
            if len(parts) >= 3:
                # The v3 panel columns are sample / pop / super_pop / gender;
                # resolve the silo key to a super-population either way.
                pops[parts[0]] = parts[2] if parts[2] in SUPERPOPULATIONS else parts[1]

    super_of = {p: sp for sp, ps in SUPERPOPULATIONS.items() for p in ps}
    samples: list[str] = []
    rows: list[np.ndarray] = []
    opener = gzip.open if str(vcf_path).endswith(".gz") else open
    with opener(vcf_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            parts = line.rstrip("\n").split("\t")
            if line.startswith("#CHROM"):
                samples = parts[9:]
                continue
            gts = [s.split(":")[0] for s in parts[9:]]
            alleles = [g.replace("|", "/").split("/") for g in gts]
            if any(a[0] == "." or (len(a) > 1 and a[1] == ".") for a in alleles):
                continue
            dosage = np.array(
                [sum(1 for a in al if a != "0") for al in alleles], dtype=np.int64
            )
            rows.append(dosage)
    if not samples:
        raise ValueError("no samples parsed; check VCF format")

    X = np.stack(rows, axis=1)
    ac = X.mean(axis=0) / 2.0
    maf = np.minimum(ac, 1 - ac)

    silos: dict[str, Silo] = {}
    for sp in SUPERPOPULATIONS:
        def _silo_of(sample: str) -> str:
            v = pops.get(sample, "")
            return v if v in SUPERPOPULATIONS else super_of.get(v, "")

        idx = [i for i, s in enumerate(samples) if _silo_of(s) == sp]
        if not idx:
            continue
        Xs = X[idx]
        labels = np.zeros(len(idx), dtype=np.int64)  # phenotype joins externally
        silos[sp] = Silo(name=sp, X=Xs, maf=maf, labels=labels,
                         causal=np.array([], dtype=int), populations=SUPERPOPULATIONS[sp])
    return Panel(silos=silos, variant_maf=maf, causal=np.array([], dtype=int),
                 effect=np.array([]))
