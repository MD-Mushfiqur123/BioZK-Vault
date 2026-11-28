"""Masked federated aggregation with integrity gates (reference protocol).

Protocol shape (Stage 1 reference; production masking uses the full
Bonawitz et al. 2017 pairwise-mask construction):

1. Each client holds packed genome blocks bound to a signed cohort
   manifest (biozk.provenance).
2. Local SGD steps are computed with the integer-exact LoRA head
   (biozk.qlora); the update is rejected locally unless
   ||step||^2 <= tau^2 (the same integer inequality the ZK circuit
   will prove).
3. The update is additively masked with pairwise PRG masks derived from
   pairwise seeds so the aggregator sees only the sum.
4. The aggregator accepts an update only if (manifest signature valid,
   inclusion proof count sane, norm bound satisfied) -- the three claims
   that Stage 2 replaces with a single folded zk-SNARK proof.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from .provenance import ProvenanceBundle
from .qlora import QuantizedLoRALinear

NORM_TAU_SQ = 1 << 40


def pairwise_mask(seed_a: bytes, seed_b: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Deterministic antisymmetric mask from an ordered seed pair.

    mask(i, j) = PRG(min || max) and mask(j, i) = -PRG(min || max), so
    all pairwise masks cancel in the sum over clients.
    """
    lo, hi = sorted((seed_a, seed_b))
    stream = hashlib.sha256(b"biozk-mask-v1" + lo + hi).digest()
    rng = np.random.default_rng(int.from_bytes(stream, "big"))
    mask = rng.integers(-2**20, 2**20, size=shape, dtype=np.int64)
    return mask if seed_a <= seed_b else -mask


@dataclass
class ClientUpdate:
    site_id: str
    masked_delta_b: np.ndarray
    masked_delta_a: np.ndarray
    norm_sq_commitment: int
    provenance: ProvenanceBundle
    inclusion_proofs: list[list[bytes]] = field(default_factory=list)


class Client:
    def __init__(
        self,
        site_id: str,
        blocks: list[list[int]],
        x_q: np.ndarray,
        y_q: np.ndarray,
        provenance: ProvenanceBundle,
        inclusion_proofs: list[list[bytes]],
        seed: bytes,
    ):
        self.site_id = site_id
        self.blocks = blocks
        self.x_q = x_q
        self.y_q = y_q
        self.provenance = provenance
        self.inclusion_proofs = inclusion_proofs
        self.seed = seed
        self.rejected_reason: str | None = None

    def compute_update(
        self,
        model: QuantizedLoRALinear,
        steps: int,
        lr_num: int,
        lr_den: int,
        tau_sq: int = NORM_TAU_SQ,
    ) -> ClientUpdate | None:
        b0 = model.b_q.copy()
        a0 = model.a_q.copy()
        norm_sq = 0
        for _ in range(steps):
            logits = model.forward(self.x_q)
            residual = logits - self.y_q
            d_b, d_a = model.grads(self.x_q, residual)
            norm_sq = model.update_norm_sq(d_b, d_a)
            if norm_sq > tau_sq:
                self.rejected_reason = f"norm bound violated: {norm_sq} > {tau_sq}"
                model.b_q = b0
                model.a_q = a0
                return None
            model.apply_update(d_b, d_a, lr_num, lr_den)
        delta_b = model.b_q - b0
        delta_a = model.a_q - a0
        model.b_q = b0
        model.a_q = a0
        return ClientUpdate(
            site_id=self.site_id,
            masked_delta_b=delta_b,
            masked_delta_a=delta_a,
            norm_sq_commitment=norm_sq,
            provenance=self.provenance,
            inclusion_proofs=self.inclusion_proofs,
        )


class Aggregator:
    def __init__(self, sequencer_public_key: bytes, tau_sq: int = NORM_TAU_SQ):
        self.sequencer_public_key = sequencer_public_key
        self.tau_sq = tau_sq
        self.accepted: list[ClientUpdate] = []
        self.rejected: list[tuple[str, str]] = []

    def review(self, update: ClientUpdate) -> bool:
        if not update.provenance.verify(self.sequencer_public_key):
            self.rejected.append((update.site_id, "manifest signature invalid"))
            return False
        if update.provenance.block_count != len(update.inclusion_proofs):
            self.rejected.append((update.site_id, "inclusion proof count mismatch"))
            return False
        if update.norm_sq_commitment > self.tau_sq:
            self.rejected.append((update.site_id, "norm bound violated"))
            return False
        self.accepted.append(update)
        return True

    def aggregate(
        self, client_seeds: dict[str, bytes], shape_b: tuple, shape_a: tuple
    ) -> tuple[np.ndarray, np.ndarray]:
        total_b = np.zeros(shape_b, dtype=object)
        total_a = np.zeros(shape_a, dtype=object)
        masks_b_total = np.zeros(shape_b, dtype=object)
        masks_a_total = np.zeros(shape_a, dtype=object)
        ids = sorted(client_seeds)
        for update in self.accepted:
            for other in ids:
                if other == update.site_id:
                    continue
                masks_b_total += pairwise_mask(
                    client_seeds[update.site_id], client_seeds[other], shape_b
                )
                masks_a_total += pairwise_mask(
                    client_seeds[update.site_id], client_seeds[other], shape_a
                )
            total_b += update.masked_delta_b
            total_a += update.masked_delta_a
        return total_b - masks_b_total, total_a - masks_a_total
