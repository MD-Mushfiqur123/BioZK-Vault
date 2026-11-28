"""Real-data (IGSR / 1000 Genomes) Stage 3 pipeline.

Nothing is fetched implicitly: either download the two inputs yourself
and pass --vcf/--panel, or pass --fetch on a networked machine (Colab,
not the sandbox) to pull them from the official IGSR host.

    # on a networked machine
    python -m experiments.run_igsr --fetch

    # then (anywhere)
    python -m experiments.run_igsr \
        --vcf data/igsr/chr22.vcf.gz \
        --panel data/igsr/integrated_call_samples_v3.20130502.ALL.panel \
        --max-variants 2000 --seeds 5

Sources (1000G 2504 high-coverage release, EBI mirror):
  VCF:   https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_2204_phased_SNV_INDEL_SV/1kGP_high_coverage_Illumina.chr22.filtered_SNV_phased.vcf.gz
  panel: https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/integrated_call_samples_v3.20130502.ALL.panel

Real IGSR genotypes carry no phenotype in the VCF, so the reported
endpoints are the protocol-level ones, which need no labels:

- utility preservation: Spearman rank correlation between the variant
  rankings produced by the biozk arm and the centralized upper bound
  (the protocol must not distort the science);
- gate behaviour: accepted-update rates and honest norm distributions
  on real genotype scale;
- privacy: fedavg eavesdropper delta-correlation MIA vs biozk
  (public-model-only) MIA;
- integrity: the same norm-gate detection block as the synthetic run.

Labelled endpoints (AUPRC on real disease panels, TCA joins) are the
follow-up run and reuse this CLI unchanged once phenotypes exist.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import data, harness, rarity
from .run_experiments import integrity_block, privacy_block

IGSR_PANEL_URL = ("https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/"
                  "1000G_2504_high_coverage/integrated_call_samples_v3.20130502.ALL.panel")
IGSR_VCF_URL = ("https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/"
                "1000G_2504_high_coverage/working/20220422_2204_phased_SNV_INDEL_SV/"
                "1kGP_high_coverage_Illumina.chr22.filtered_SNV_phased.vcf.gz")


def fetch(data_dir: Path) -> tuple[Path, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    vcf_path = data_dir / "chr22.vcf.gz"
    panel_path = data_dir / "integrated_call_samples_v3.20130502.ALL.panel"
    for url, path in ((IGSR_VCF_URL, vcf_path), (IGSR_PANEL_URL, panel_path)):
        if path.exists():
            print(f"cached: {path}")
            continue
        print(f"fetching {url}")
        urllib.request.urlretrieve(url, path)
    return vcf_path, panel_path


def stratified_subsample(maf: np.ndarray, max_variants: int) -> np.ndarray:
    """Keep every rare variant, then low-frequency, then common, up to
    the budget (rarity is the discovery target; never subsample it away)."""
    bins = data.maf_bins(maf)
    order: list[np.ndarray] = []
    for bin_name in (data.RARE_BIN, data.LOWFREQ_BIN, data.COMMON_BIN):
        order.append(np.flatnonzero(bins == bin_name))
    keep: list[int] = []
    for idx in order:
        if len(keep) >= max_variants:
            break
        keep.extend(idx[: max_variants - len(keep)].tolist())
    return np.array(sorted(keep), dtype=np.int64)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0


def _mean_ci(values: list[float]) -> dict | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    lo, hi = rarity.bootstrap_ci(np.array(vals))
    return {"mean": float(np.mean(vals)), "ci95": [lo, hi], "n": len(vals)}


def run(vcf: Path, panel: Path, max_variants: int, seeds: int, rounds: int,
        steps: int, out_dir: Path) -> dict:
    full_panel = data.load_igsr_vcf(str(vcf), str(panel))
    keep = stratified_subsample(full_panel.variant_maf, max_variants)
    in_features = len(keep)

    silos: dict[str, data.Silo] = {}
    for name, silo in full_panel.silos.items():
        silos[name] = data.Silo(
            name=silo.name, X=silo.X[:, keep], maf=silo.maf[keep],
            labels=silo.labels, causal=np.array([], dtype=int),
            populations=silo.populations,
        )
    panel_ = data.Panel(silos=silos, variant_maf=full_panel.variant_maf[keep],
                        causal=np.array([], dtype=int), effect=np.array([]))

    bins = data.maf_bins(panel_.variant_maf)
    panel_stats = {
        "samples_per_silo": {n: int(len(s.labels)) for n, s in silos.items()},
        "n_variants_kept": in_features,
        "maf_bins_kept": {b: int((bins == b).sum())
                          for b in (data.RARE_BIN, data.LOWFREQ_BIN, data.COMMON_BIN)},
    }
    print("panel:", json.dumps(panel_stats))

    arms = ["centralized", "fedavg", "tee", "biozk"]
    results: dict[str, list[dict]] = {a: [] for a in arms}
    for seed in range(seeds):
        for arm in arms:
            res = harness.run_arm(arm, panel_, seed=seed, rounds=rounds,
                                  steps=steps, in_features=in_features, rank=1)
            results[arm].append(res)

    # Utility preservation: Spearman rank agreement of each arm's variant
    # ranking with the centralized upper bound on the same seed. A protocol
    # that distorts the ranking distorts the science; biozk must sit at 1.0.
    cent_rank = {seed: np.asarray(results["centralized"][seed]["variant_scores"])
                 for seed in range(seeds)}
    utility = {}
    for arm in ("fedavg", "tee", "biozk"):
        rhos = [_spearman(cent_rank[s], np.asarray(results[arm][s]["variant_scores"]))
                for s in range(seeds)]
        utility[arm] = _mean_ci(rhos)

    # Privacy attacks on one seed of the real panel (no phenotype needed).
    privacy = privacy_block(panel_, {"in_features": in_features, "rank": 1})

    # Integrity: norm-gate poisoning detection on the biozk arm.
    from biozk.qlora import QuantizedLoRALinear
    model = QuantizedLoRALinear(in_features, 1, 1, seed=0)
    honest = [float(n) for r in results["biozk"] for n in r["honest_norms"]]
    integrity = integrity_block(model, honest, max(20, 4 * seeds))

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {"vcf": str(vcf), "panel": str(panel), "max_variants": max_variants,
                   "seeds": seeds, "rounds": rounds, "steps": steps,
                   "in_features": in_features},
        "command": f"python -m experiments.run_igsr --vcf {vcf} --panel {panel} "
                   f"--max-variants {max_variants} --seeds {seeds}",
        "platform": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "machine": platform.machine()},
        "panel_stats": panel_stats,
        "utility_rank_agreement_with_centralized": utility,
        "privacy": privacy,
        "integrity": integrity,
        "endpoints": {
            arm: {
                "accepted_updates": sum(len(r["honest_norms"]) for r in rs),
                "rejection_events": sum(len(r["rejected_updates"]) for r in rs),
                "accepted_norm_sq_median": float(np.median(
                    [n for r in rs for n in r["honest_norms"]]))
                if any(r["honest_norms"] for r in rs) else None,
                "holdout_auprc": _mean_ci([r["holdout_auprc"] for r in rs]),
            }
            for arm, rs in results.items()
        },
        "raw": {arm: rs for arm, rs in results.items()},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "igsr_results.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"wrote {out_path}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="BioZK-Vault real-data (IGSR) run")
    ap.add_argument("--fetch", action="store_true",
                    help="download VCF + panel from IGSR (networked machine only)")
    ap.add_argument("--vcf", type=Path, default=Path("data/igsr/chr22.vcf.gz"))
    ap.add_argument("--panel", type=Path,
                    default=Path("data/igsr/integrated_call_samples_v3.20130502.ALL.panel"))
    ap.add_argument("--max-variants", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    if args.fetch:
        args.vcf, args.panel = fetch(Path("data/igsr"))
    if not args.vcf.exists() or not args.panel.exists():
        ap.error(f"missing inputs: {args.vcf} / {args.panel} "
                 f"(pass --fetch on a networked machine, or supply files)")
    run(args.vcf, args.panel, args.max_variants, args.seeds, args.rounds,
        args.steps, args.out)


if __name__ == "__main__":
    main()
