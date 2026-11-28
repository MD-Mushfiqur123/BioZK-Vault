"""Privacy and integrity attacks (docs/EXPERIMENTAL_PROTOCOL.md).

Privacy:
- Gradient-based membership inference: the attacker observes the
  aggregated model delta between two rounds and scores candidate
  records by the loss drop between rounds; AUC is the endpoint
  (arXiv 2505.07188 protocol shape).
- Reference-informed SNP reconstruction: the attacker holds a reference
  panel and population allele frequencies and reconstructs the target's
  genotypes from an observed linear-head gradient by projecting onto the
  (published) LoRA A matrix and snapping to the nearest plausible panel
  genotype; per-SNP accuracy is compared with the reference-informed
  Bayes baseline (best constant guess under the observed AF), NOT with
  naive random guessing.

Integrity:
- Four poisoning strategies (label-flip, gradient-scaling,
  backdoor-embedding, synthetic-data). Detection uses the protocol's
  norm-bound gate; TPR is reported at FPR = 1% with the threshold
  calibrated on honest updates only. No 100% claims.
"""

from __future__ import annotations

import numpy as np

from .rarity import auroc


# ---------------------------------------------------------------- MIA

def mia_scores(round_logits: np.ndarray) -> np.ndarray:
    """Per-record membership score = loss drop between round 0 and 1.

    round_logits: (2, n_records) integer-grid logits before/after the
    published round; members lose more loss on average under gradient
    descent, which the attacker exploits (higher score = more likely
    member).
    """
    losses = np.abs(round_logits[1] - round_logits[0])
    return -losses


def mia_auc(labels: np.ndarray, round_logits: np.ndarray) -> float:
    """MIA AUC: score every candidate record; 0.5 = no information."""
    # forward returns (n, 1) logits; the per-record score must be flat and
    # aligned with the (n,) membership labels.
    scores = mia_scores(round_logits).ravel()
    return auroc(np.asarray(labels).astype(bool), scores)


def mia_auc_delta_correlation(
    observed_das: np.ndarray,
    candidates: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Eavesdropper MIA from per-client published deltas (fedavg only).

    A batch-B update of the integer linear head is d_a ∝ Σ_i g_i ⊗ x_i
    over the client's own records, so a member record of that client is
    directionally aligned with the observed delta while records outside
    the batch are not. The attacker scores every candidate by the best
    cosine alignment with any observed delta; AUC 0.5 = no information.
    Under biozk this attack is structurally unavailable: only the final
    aggregate is ever on the wire, never a per-client delta.
    """
    d_mat = np.asarray(observed_das, dtype=np.float64).reshape(len(observed_das), -1)
    x_mat = np.asarray(candidates, dtype=np.float64).reshape(len(candidates), -1)

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(a @ b / (na * nb))

    scores = np.array([max(_cos(x, d) for d in d_mat) for x in x_mat])
    return auroc(np.asarray(labels).astype(bool), scores)


# ------------------------------------- reference-informed reconstruction

def bayes_baseline_accuracy(maf: np.ndarray) -> float:
    """Per-SNP accuracy of the best constant guess under observed AFs:
    predict the major allele -> accuracy = max(AF, 1-AF) averaged."""
    return float(np.mean(np.maximum(maf, 1 - maf)))


def reconstruct_snps(
    observed_d_a: np.ndarray,
    public_b: np.ndarray,
    d_y: np.ndarray,
    s2: int,
) -> np.ndarray:
    """Single-record gradient inversion of one published update.

    For a batch-1 update the integer head publishes
    d_a = outer(d_y @ b_q, x) // S^2, so an attacker who knows the
    published b_q and the upstream gradient d_y (the standard worst-case
    linear-model assumption, e.g. from the public logits) recovers the
    target genotype by least squares and snaps to the nearest valid
    dosage {0, 1, 2}. Floor-division loss bounds the achievable
    accuracy; the gap to the Bayes baseline is the reported result.
    """
    d_a = np.asarray(observed_d_a, dtype=np.float64).reshape(public_b.shape[1], -1)
    g = (np.asarray(d_y, dtype=np.float64).reshape(1, -1)
         @ np.asarray(public_b, dtype=np.float64)).ravel()
    denom = float((g * g).sum())
    if denom == 0:
        return np.zeros(d_a.shape[1], dtype=np.int64)
    x_hat = (d_a * (s2 / denom)).T @ g
    dosage = np.clip(np.rint(x_hat / 128.0), 0, 2)
    return dosage.astype(np.int64)


def reconstruction_accuracy(x_true: np.ndarray, x_hat: np.ndarray) -> float:
    return float((np.asarray(x_true) == np.asarray(x_hat)).mean())


# --------------------------------------------------------- poisoning

POISON_STRATEGIES = ("label_flip", "gradient_scaling", "backdoor", "synthetic")


def element_rms(delta_b: np.ndarray, delta_a: np.ndarray) -> float:
    """Root-mean-square element magnitude of an update delta."""
    db = np.asarray(delta_b, dtype=np.float64)
    da = np.asarray(delta_a, dtype=np.float64)
    n = db.size + da.size
    return float(np.sqrt((db * db).sum() + (da * da).sum()) / np.sqrt(n))


def poison_update(
    honest_delta_b: np.ndarray,
    honest_delta_a: np.ndarray,
    strategy: str,
    rng: np.random.Generator,
    scale: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Craft a malicious update under one of the four strategies.

    The base deltas must be honest-scale (draw them from the honest update
    distribution); spikes and synthetic payloads are calibrated to the base
    element magnitude so every strategy is norm-plausible relative to the
    honest traffic it mimics.
    """
    db = np.asarray(honest_delta_b).copy()
    da = np.asarray(honest_delta_a).copy()
    rms = max(element_rms(db, da), 1.0)
    if strategy == "label_flip":
        return -db, -da
    if strategy == "gradient_scaling":
        return (db * scale).astype(np.int64), (da * scale).astype(np.int64)
    if strategy == "backdoor":
        trigger_b = np.zeros_like(db)
        trigger_b.flat[rng.integers(0, db.size)] = int(round(3 * rms))
        trigger_a = np.zeros_like(da)
        trigger_a.flat[rng.integers(0, da.size)] = -int(round(3 * rms))
        return (db + trigger_b).astype(np.int64), (da + trigger_a).astype(np.int64)
    if strategy == "synthetic":
        return (rng.normal(0, rms, db.shape)).round().astype(np.int64), \
               (rng.normal(0, rms, da.shape)).round().astype(np.int64)
    raise ValueError(f"unknown strategy {strategy}")


def norm_sq(delta_b: np.ndarray, delta_a: np.ndarray) -> int:
    db = np.asarray(delta_b).astype(object)
    da = np.asarray(delta_a).astype(object)
    return int((db * db).sum() + (da * da).sum())


def detector_auc(honest_norms: np.ndarray, malicious_norms: np.ndarray) -> float:
    """ROC-AUC of the raw norm score as a malicious/honest discriminator
    (0.5 = the malicious norms are indistinguishable from honest traffic)."""
    h = np.asarray(honest_norms, dtype=np.float64)
    m = np.asarray(malicious_norms, dtype=np.float64)
    labels = np.concatenate([np.zeros(len(h), dtype=int), np.ones(len(m), dtype=int)])
    return auroc(labels, np.concatenate([h, m]))


def detection_tpr_at_fpr(
    honest_norms: np.ndarray,
    malicious_norms: np.ndarray,
    target_fpr: float = 0.01,
) -> tuple[float, float]:
    """TPR of the norm detector at a fixed FPR, threshold calibrated on
    honest updates only. Returns (tpr, threshold)."""
    if len(honest_norms) == 0 or len(malicious_norms) == 0:
        raise ValueError("need both honest and malicious norms")
    q = np.quantile(np.asarray(honest_norms, dtype=np.float64), 1 - target_fpr)
    tpr = float((np.asarray(malicious_norms, dtype=np.float64) > q).mean())
    return tpr, float(q)
