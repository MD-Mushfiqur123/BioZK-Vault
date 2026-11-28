"""CLI for the Stage 3 experiments.

    python -m experiments.run_experiments --smoke          # fast smoke run
    python -m experiments.run_experiments --seeds 20       # paper-config run

Every number is written to results/<name>.json together with the exact
command and seed manifest (reproducibility rule in
docs/EXPERIMENTAL_PROTOCOL.md: no number in the paper without a
producing command).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import attacks, data, harness, rarity


def _mean_ci(values: list[float]) -> dict | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    lo, hi = rarity.bootstrap_ci(np.array(vals))
    return {"mean": float(np.mean(vals)), "ci95": [lo, hi], "n": len(vals)}


def integrity_block(model, honest_norms: list[float], n_draws: int) -> dict:
    """Norm-gate poisoning detection shared by the synthetic and IGSR runs.

    Honest norms are squared L2 norms; the malicious base deltas are drawn
    from the honest update scale (a constant-3 base sits orders of
    magnitude below real traffic and makes every strategy trivially
    separable). Gradient scaling gets a full operating curve; the other
    strategies are norm-plausible by construction and are reported as
    norm-gate-orthogonal (their AUC ~ 0.5 is the honest result).
    """
    honest_arr = np.array(honest_norms, dtype=np.float64)
    n_elems = model.b_q.size + model.a_q.size
    rms = float(np.sqrt(max(np.median(honest_arr), 1.0) / n_elems))
    base_rng = np.random.default_rng(7)
    base_delta_b = np.round(base_rng.normal(0.0, rms, model.b_q.shape)).astype(np.int64)
    base_delta_a = np.round(base_rng.normal(0.0, rms, model.a_q.shape)).astype(np.int64)

    integrity: dict = {}
    scales = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
    for strat in attacks.POISON_STRATEGIES:
        if strat == "gradient_scaling":
            curve = {}
            for sc in scales:
                mal = []
                for k in range(n_draws):
                    pdb, pda = attacks.poison_update(
                        base_delta_b, base_delta_a, strat,
                        np.random.default_rng(1000 + k), scale=sc)
                    mal.append(attacks.norm_sq(pdb, pda))
                mal_arr = np.array(mal, dtype=np.float64)
                tpr, thr = attacks.detection_tpr_at_fpr(honest_arr, mal_arr)
                curve[f"x{int(sc)}"] = {"tpr_at_fpr_1pct": tpr,
                                        "detector_auc": attacks.detector_auc(honest_arr, mal_arr),
                                        "threshold_norm_sq": thr}
            integrity[strat] = {"curve": curve, "base_element_rms": rms}
            continue
        mal = []
        for k in range(n_draws):
            pdb, pda = attacks.poison_update(base_delta_b, base_delta_a, strat,
                                             np.random.default_rng(1000 + k))
            mal.append(attacks.norm_sq(pdb, pda))
        if len(honest_arr) >= 2:
            mal_arr = np.array(mal, dtype=np.float64)
            tpr, thr = attacks.detection_tpr_at_fpr(honest_arr, mal_arr)
            integrity[strat] = {"tpr_at_fpr_1pct": tpr,
                                "detector_auc": attacks.detector_auc(honest_arr, mal_arr),
                                "threshold_norm_sq": thr,
                                "base_element_rms": rms,
                                "n_honest": len(honest_arr), "n_malicious": len(mal)}
    return integrity


def privacy_block(panel, cfg: dict) -> dict:
    """MIA + reconstruction on the leaking arm (fedavg) vs the masked arm
    (biozk), one seed.

    Threat models differ by arm and are measured separately:
    - fedavg eavesdropper: sees per-client raw deltas -> best attack is
      delta-correlation MIA (a member record aligns with its client's
      published d_a); the loss-drop MIA from the public model is also
      reported for reference.
    - biozk eavesdropper: per-client deltas are never on the wire, so
      only the public-model loss-drop MIA is available (structural
      defense; delta-correlation and per-record reconstruction report
      None = attack surface absent).
    """
    privacy = {}
    from biozk.qlora import S
    s2 = S * S
    for arm in ("fedavg", "biozk"):
        sr = harness.single_round_published(arm, panel, seed=0,
                                            target_silo=panel.train_silos[0],
                                            in_features=cfg["in_features"],
                                            rank=cfg["rank"])
        labels = np.asarray(sr["mia_labels"])
        if len(set(labels.tolist())) < 2:
            privacy[arm] = {"mia_auc": None, "mia_loss_drop_public_model": None,
                            "snp_reconstruction_accuracy": None,
                            "note": "candidate set lacks both classes "
                                    "(silo smaller than 2 x batch)"}
            continue
        mia_loss_drop = attacks.mia_auc(sr["mia_labels"], sr["mia_logits"])
        target_dosage = (sr["target_x_q"][0] // 128).astype(np.int64)
        rec = None
        mia_corr = None
        if arm == "fedavg":
            das = [v for (k, v) in sr["published"] if k == "delta_a"]
            mia_corr = attacks.mia_auc_delta_correlation(
                das, sr["mia_candidates"], sr["mia_labels"])
            d_a = das[0]  # first client's delta_a (rank, in)
            d_y = np.ones((1, 1)) * 256  # worst-case known upstream gradient
            x_hat = attacks.reconstruct_snps(d_a, sr["b_q"], d_y, s2)
            rec = attacks.reconstruction_accuracy(target_dosage, x_hat)
        privacy[arm] = {
            "mia_auc": mia_corr if mia_corr is not None else mia_loss_drop,
            "mia_loss_drop_public_model": mia_loss_drop,
            "snp_reconstruction_accuracy": rec,
            "bayes_baseline": attacks.bayes_baseline_accuracy(
                panel.variant_maf[:cfg["in_features"]]),
        }
    return privacy


def run(smoke: bool, seeds: int, out_dir: Path) -> dict:
    if smoke:
        cfg = dict(samples_per_silo=40, n_variants=256, n_causal_rare=8,
                   rounds=2, steps=2, in_features=256, rank=1, seeds=2, name="smoke")
    else:
        # steps=1: a 2-step inner update saturates int8 weights and blows
        # past the tau norm budget at head width 512 (the C3 gate then
        # correctly rejects every honest client); one gradient step per
        # round keeps updates inside the proved bound.
        cfg = dict(samples_per_silo=200, n_variants=2000, n_causal_rare=20,
                   rounds=3, steps=1, in_features=512, rank=1, seeds=seeds,
                   name="main")

    out_dir.mkdir(parents=True, exist_ok=True)
    arms = ["centralized", "fedavg", "dp_fedavg_eps10", "dp_fedavg_eps1",
            "dp_fedavg_eps0.1", "tee", "biozk"]
    results: dict[str, list[dict]] = {a: [] for a in arms}

    for seed in range(cfg["seeds"]):
        panel = data.synthetic_panel(cfg["samples_per_silo"], cfg["n_variants"],
                                     cfg["n_causal_rare"], seed=seed,
                                     head_features=cfg["in_features"])
        for arm in arms:
            epsilon = None
            base = arm
            if arm.startswith("dp_fedavg"):
                epsilon = float(arm.rsplit("eps", 1)[1])
                base = "dp_fedavg"
            res = harness.run_arm(base, panel, seed=seed, rounds=cfg["rounds"],
                                  steps=cfg["steps"], epsilon=epsilon,
                                  in_features=cfg["in_features"],
                                  rank=cfg["rank"])
            results[arm].append(res)

    # Privacy attacks on one seed (see privacy_block docstring).
    panel = data.synthetic_panel(cfg["samples_per_silo"], cfg["n_variants"],
                                 cfg["n_causal_rare"], seed=0,
                                 head_features=cfg["in_features"])
    privacy = privacy_block(panel, cfg)

    # Integrity: poisoning detection on the biozk arm.
    from biozk.qlora import QuantizedLoRALinear
    model = QuantizedLoRALinear(cfg["in_features"], 1, cfg["rank"], seed=0)
    honest = [float(n) for r in results["biozk"] for n in r["honest_norms"]]
    integrity = integrity_block(model, honest, max(20, 4 * cfg["seeds"]))

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": cfg,
        "command": "python -m experiments.run_experiments " +
                   ("--smoke" if smoke else f"--seeds {seeds}"),
        "platform": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "machine": platform.machine()},
        "endpoints": {
            arm: {
                "variant_auprc_rare": _mean_ci([r["variant_auprc_rare"] for r in rs]),
                "holdout_auprc": _mean_ci([r["holdout_auprc"] for r in rs]),
                "holdout_auroc": _mean_ci([r["holdout_auroc"] for r in rs]),
                "rejection_events": sum(len(r["rejected_updates"]) for r in rs),
            }
            for arm, rs in results.items()
        },
        "privacy": privacy,
        "integrity": integrity,
        "raw": {arm: rs for arm, rs in results.items()},
    }

    out_path = out_dir / f"{cfg['name']}_results.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"wrote {out_path}")

    print(f"\n{'arm':24s} {'AUPRC(rare)':>14s} {'holdout AUROC':>14s}")
    for arm in arms:
        e = summary["endpoints"][arm]
        a = e["variant_auprc_rare"]
        h = e["holdout_auroc"]
        print(f"{arm:24s} "
              f"{a['mean'] if a else float('nan'):>14.4f} "
              f"{h['mean'] if h else float('nan'):>14.4f}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="BioZK-Vault Stage 3 experiments")
    ap.add_argument("--smoke", action="store_true", help="fast smoke run")
    ap.add_argument("--seeds", type=int, default=20, help="number of seeds (main run)")
    ap.add_argument("--out", type=Path, default=Path("results"), help="output dir")
    args = ap.parse_args()
    run(smoke=args.smoke, seeds=args.seeds, out_dir=args.out)


if __name__ == "__main__":
    main()
