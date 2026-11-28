"""Five privacy/integrity arms over the integer-exact LoRA head
(docs/EXPERIMENTAL_PROTOCOL.md):

| Arm              | Confidentiality      | Integrity            | Noise    |
|------------------|----------------------|----------------------|----------|
| centralized      | none                 | n/a                  | none     |
| fedavg           | none                 | none                 | none     |
| dp_fedavg(eps)   | DP                   | none                 | Gaussian |
| tee              | enclave              | attestation          | none     |
| biozk            | secure aggregation   | zk-proved gates      | none     |

All arms train the same `biozk.qlora.QuantizedLoRALinear` head on the
same silos, so every measured difference comes from the protocol layer,
not the model. Primary endpoint: AUPRC over the rare-MAF variant bin
(pathogenicity ranking by effective weight magnitude); secondary:
holdout sample-level AUPRC/AUROC on the AMR silo.

Reference scale: out_features=1, rank=1 (the LoRA head degenerates to a
rank-1 correction of a frozen linear score); the composed C2 circuit and
the paper runs use larger shapes with identical semantics.
"""

from __future__ import annotations

import hashlib

import numpy as np

from biozk.protocol import Aggregator, Client, NORM_TAU_SQ
from biozk.provenance import build_provenance, generate_signing_key
from biozk.qlora import QuantizedLoRALinear

from .data import HOLDOUT_SILO, Panel
from .rarity import auprc, auroc, rare_mask

DP_DELTA = 1e-5


def dp_sigma(epsilon: float, sensitivity: float, delta: float = DP_DELTA) -> float:
    """Gaussian-mechanism sigma for (epsilon, delta)-DP with L2 sensitivity.

    The sensitivity is the protocol's own norm bound tau (a proved
    property of every accepted update), the worst case the aggregator
    must assume; this is documented as a conservative choice.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    return float(sensitivity * np.sqrt(2.0 * np.log(1.25 / delta)) / epsilon)


def _clip_update(upd, clip_c: float):
    """L2-clip a client update to norm <= clip_c (integer grid)."""
    norm = float(np.sqrt(upd.norm_sq_commitment))
    if norm > clip_c:
        scale = clip_c / norm
        upd.masked_delta_b = (upd.masked_delta_b * scale).round().astype(np.int64)
        upd.masked_delta_a = (upd.masked_delta_a * scale).round().astype(np.int64)
    return upd


def _stable_seed(site_id: str, round_idx: int) -> int:
    h = hashlib.sha256(f"{site_id}:{round_idx}".encode()).digest()
    return int.from_bytes(h[:4], "big")


def _make_client(silo, sequencer_sk: bytes, round_idx: int, in_features: int | None = None,
                 batch: int = 16):
    blocks = [[int(v) for v in chunk] for chunk in np.array_split(silo.X[0][:64], 4)]
    bundle, proofs = build_provenance(silo.name, blocks, sequencer_sk)
    x_q = (silo.X[:batch, :in_features].astype(np.float64) / 2.0 * 256).round().astype(np.int64)
    y_q = (silo.labels[:batch] * 256).astype(np.int64).reshape(-1, 1)
    return Client(silo.name, blocks, x_q, y_q, bundle, proofs,
                  _stable_seed(silo.name, round_idx).to_bytes(16, "big"))


def _train_round(model, clients, steps, lr_num, lr_den, arm, epsilon, tau_sq, sequencer_pk,
                 dp_clip_c: float = 1 << 12):
    """One federated round.

    Returns (delta_b, delta_a, rejected_ids, norms, published_updates)
    where published_updates holds exactly what the aggregator sees:
    raw per-client deltas (fedavg / dp_fedavg) or the unmasked
    masked-sum aggregate (tee / biozk).
    """
    gated = arm in ("tee", "biozk")
    agg = Aggregator(sequencer_pk, tau_sq=tau_sq) if gated else None
    seeds = {c.site_id: c.seed for c in clients}
    deltas, rejected, norms, published = [], [], [], []
    for c in clients:
        upd = c.compute_update(model, steps, lr_num, lr_den, tau_sq=tau_sq)
        if upd is None:
            rejected.append(c.site_id)
            continue
        norms.append(int(upd.norm_sq_commitment))
        if arm == "dp_fedavg":
            # DP-FedAvg: L2-clip the update to the privacy budget C, then
            # add Gaussian noise calibrated to C (not to the protocol's
            # tau, which would make every epsilon tier indistinguishable).
            upd = _clip_update(upd, dp_clip_c)
            sigma = dp_sigma(epsilon, dp_clip_c)
            rng = np.random.default_rng(_stable_seed(c.site_id, steps))
            upd.masked_delta_b = upd.masked_delta_b + rng.normal(
                0, sigma, upd.masked_delta_b.shape).round().astype(np.int64)
            upd.masked_delta_a = upd.masked_delta_a + rng.normal(
                0, sigma, upd.masked_delta_a.shape).round().astype(np.int64)
        if gated:
            agg.review(upd)
        else:
            deltas.append(upd)
            published.append(("delta_b", upd.masked_delta_b))
            published.append(("delta_a", upd.masked_delta_a))
    if gated and agg.accepted:
        db, da = agg.aggregate(seeds,
                               agg.accepted[0].masked_delta_b.shape,
                               agg.accepted[0].masked_delta_a.shape)
        n = len(agg.accepted)
        published.append(("aggregate_b", db))
        published.append(("aggregate_a", da))
    elif deltas:
        db = sum(d.masked_delta_b for d in deltas)
        da = sum(d.masked_delta_a for d in deltas)
        n = len(deltas)
    else:
        db = np.zeros_like(model.b_q)
        da = np.zeros_like(model.a_q)
        n = 1
    return db / n, da / n, rejected, norms, published


def variant_ranking_scores(model: QuantizedLoRALinear) -> np.ndarray:
    """Pathogenicity score per variant: |effective weight| of the head.

    The effective linear map of the quantized LoRA head is W + B A;
    with out_features=1 the per-variant contribution is |w + (B A)[0]|.
    """
    w = model.w_q.reshape(-1)
    ba = (model.b_q @ model.a_q).reshape(-1)
    return np.abs(w + (ba[: len(w)] if len(ba) >= len(w) else 0))


def _holdout_metrics(model, panel, in_features, batch=64):
    holdout = panel.holdout
    batch = min(batch, len(holdout.labels))
    x_hold = (holdout.X[:batch, :in_features].astype(np.float64) / 2.0 * 256).round().astype(np.int64)
    hold_scores = model.forward(x_hold).ravel()
    hold_labels = holdout.labels[:batch]
    ok = 0 < hold_labels.sum() < len(hold_labels)
    return {
        "holdout_auprc": auprc(hold_labels, hold_scores) if ok else None,
        "holdout_auroc": auroc(hold_labels, hold_scores) if ok else None,
    }


def run_arm(
    arm: str,
    panel: Panel,
    seed: int,
    steps: int = 2,
    lr: tuple[int, int] = (1, 1),
    rounds: int = 3,
    epsilon: float | None = None,
    in_features: int = 256,
    rank: int = 1,
    tau_sq: int = NORM_TAU_SQ,
) -> dict:
    """Run one arm on one panel/seed and return all endpoints."""
    sequencer_sk, sequencer_pk = generate_signing_key()
    model = QuantizedLoRALinear(in_features, 1, rank, seed=seed)
    clients = [_make_client(panel.silos[name], sequencer_sk, 0, in_features)
               for name in panel.train_silos]

    honest_norms: list[int] = []
    rejected_total: list[str] = []
    round_logits = None
    for rnd in range(rounds):
        pre = model.forward(np.concatenate([c.x_q for c in clients]))
        db, da, rejected, norms, _ = _train_round(
            model, clients, steps, lr[0], lr[1], arm, epsilon, tau_sq, sequencer_pk
        )
        honest_norms.extend(norms)
        rejected_total.extend(rejected)
        model.apply_update(db, da, lr[0], lr[1])
        post = model.forward(np.concatenate([c.x_q for c in clients]))
        round_logits = np.stack([pre, post])

    var_scores = variant_ranking_scores(model)
    # The head ranks the first `in_features` variants only; restrict the
    # endpoint masks to that window (causal variants are drawn inside it).
    maf_head = panel.variant_maf[:in_features]
    rare = rare_mask(maf_head)
    causal = np.zeros(len(maf_head), dtype=bool)
    causal[panel.causal[panel.causal < in_features]] = True
    idx = np.flatnonzero(rare)
    pos = causal[idx]

    out = {
        "arm": arm,
        "seed": seed,
        "epsilon": epsilon,
        "variant_auprc_rare": auprc(pos.astype(int), var_scores[idx])
        if pos.any() and (~pos).any() else None,
        "rejected_updates": sorted(set(rejected_total)),
        "honest_norms": honest_norms,
        "variant_scores": var_scores.tolist(),
        "round_logits": round_logits.tolist() if round_logits is not None else None,
    }
    out.update(_holdout_metrics(model, panel, in_features))
    return out


def single_round_published(
    arm: str,
    panel: Panel,
    seed: int,
    target_silo: str,
    in_features: int = 256,
    rank: int = 1,
) -> dict:
    """Run two rounds and return what the aggregator sees plus the target
    record's true quantized genotype, for the reconstruction attack.

    Round 1 makes b_q nonzero (otherwise d_a leaks nothing); round 2's
    published updates are returned. For fedavg these are per-client raw
    deltas (the leak); for tee/biozk only the masked aggregate is
    published (the protocol's confidentiality claim).

    Also returns round-2 pre/post logits over a candidate set (trained
    rows = members, untrained rows from the same silos = nonmembers)
    with the true membership labels, for the MIA.
    """
    sequencer_sk, sequencer_pk = generate_signing_key()
    model = QuantizedLoRALinear(in_features, 1, rank, seed=seed)
    clients = {name: _make_client(panel.silos[name], sequencer_sk, 0, in_features)
               for name in panel.train_silos}
    published = []
    target_x_q = clients[target_silo].x_q

    members = np.concatenate([clients[name].x_q for name in sorted(clients)])
    nonmembers = np.concatenate([
        (panel.silos[name].X[16:32, :in_features].astype(np.float64) / 2.0 * 256).round().astype(np.int64)
        for name in sorted(clients)
    ])
    candidates = np.concatenate([members, nonmembers])
    labels = np.concatenate([np.ones(len(members), dtype=int),
                             np.zeros(len(nonmembers), dtype=int)])

    for rnd in range(2):
        pre = model.forward(candidates)
        db, da, _, _, pub = _train_round(model, list(clients.values()), 1, 1, 1,
                                         arm, None, NORM_TAU_SQ, sequencer_pk)
        model.apply_update(db, da, 1, 1)
        post = model.forward(candidates)
        published = pub
    return {
        "published": published,
        "target_x_q": target_x_q,
        "b_q": model.b_q,
        "client_x_q": {name: clients[name].x_q for name in clients},
        "mia_labels": labels,
        "mia_logits": np.stack([pre, post]),
        "mia_candidates": candidates,
        "model": model,
    }
