"""Data provenance: signed cohort manifests and Merkle commitments.

The circuit-facing commitment is SHA-256 in this reference scaffold;
docs/CIRCUIT_SPEC.md specifies the Poseidon2 replacement so the same
Merkle logic runs inside a Plonkish circuit with lookup-friendly gates.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)


def _hash(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def block_leaf(field_elements: list[int], site_id: str, block_index: int) -> bytes:
    """Leaf commitment for one packed genome block.

    Domain separation prevents leaf/branch ambiguity and cross-site
    replay of block commitments.
    """
    payload = b"biozk-leaf-v1" + site_id.encode() + block_index.to_bytes(8, "big")
    for element in field_elements:
        payload += element.to_bytes(32, "little")
    return _hash(payload)


def merkle_root(leaves: list[bytes]) -> bytes:
    if not leaves:
        return _hash(b"biozk-empty-v1")
    level = list(leaves)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        level = [
            _hash(b"biozk-node-v1" + level[i] + level[i + 1])
            for i in range(0, len(level), 2)
        ]
    return level[0]


def merkle_proof(leaves: list[bytes], index: int) -> list[bytes]:
    """Inclusion proof: list of sibling hashes bottom-up."""
    if index < 0 or index >= len(leaves):
        raise IndexError("leaf index out of range")
    level = list(leaves)
    idx = index
    proof = []
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        sibling = idx ^ 1
        proof.append(level[sibling])
        level = [
            _hash(b"biozk-node-v1" + level[i] + level[i + 1])
            for i in range(0, len(level), 2)
        ]
        idx //= 2
    return proof


def verify_merkle_proof(leaf: bytes, proof: list[bytes], index: int, root: bytes) -> bool:
    current = leaf
    for sibling in proof:
        if index % 2 == 0:
            current = _hash(b"biozk-node-v1" + current + sibling)
        else:
            current = _hash(b"biozk-node-v1" + sibling + current)
        index //= 2
    return current == root


def generate_signing_key() -> tuple[bytes, bytes]:
    key = Ed25519PrivateKey.generate()
    priv = key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    pub = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return priv, pub


@dataclass
class CohortManifest:
    """Signed statement of what a site is authorized to train on."""

    site_id: str
    block_hashes: list[bytes]
    consent_root: bytes
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    signature: bytes | None = None

    def signing_payload(self) -> bytes:
        payload = {
            "site_id": self.site_id,
            "block_hashes": [h.hex() for h in self.block_hashes],
            "consent_root": self.consent_root.hex(),
            "created_at": self.created_at,
        }
        return json.dumps(payload, sort_keys=True).encode()

    def sign(self, private_key: bytes) -> None:
        self.signature = Ed25519PrivateKey.from_private_bytes(private_key).sign(
            self.signing_payload()
        )

    def verify(self, public_key: bytes) -> bool:
        if self.signature is None:
            return False
        try:
            Ed25519PublicKey.from_public_bytes(public_key).verify(
                self.signature, self.signing_payload()
            )
        except InvalidSignature:
            return False
        return True


@dataclass
class ProvenanceBundle:
    """Everything an aggregator needs to verify one client's data claim."""

    site_id: str
    root: bytes
    block_count: int
    manifest: CohortManifest

    def verify(self, sequencer_public_key: bytes) -> bool:
        if not self.manifest.verify(sequencer_public_key):
            return False
        if self.manifest.site_id != self.site_id:
            return False
        if self.root not in self.manifest.block_hashes:
            return False
        return True


def build_provenance(
    site_id: str,
    blocks: list[list[int]],
    sequencer_private_key: bytes,
) -> tuple[ProvenanceBundle, list[list[bytes]]]:
    """Create a signed provenance bundle for a site's packed genome blocks.

    Returns the bundle plus per-block Merkle inclusion proofs against the
    site root.
    """
    leaves = [
        block_leaf(elements, site_id, i) for i, elements in enumerate(blocks)
    ]
    root = merkle_root(leaves)
    manifest = CohortManifest(
        site_id=site_id,
        block_hashes=[root],
        consent_root=_hash(site_id.encode() + b"consent-v1"),
    )
    manifest.sign(sequencer_private_key)
    bundle = ProvenanceBundle(
        site_id=site_id, root=root, block_count=len(blocks), manifest=manifest
    )
    proofs = [merkle_proof(leaves, i) for i in range(len(leaves))]
    return bundle, proofs


def verify_block_inclusion(
    bundle: ProvenanceBundle,
    field_elements: list[int],
    block_index: int,
    proof: list[bytes],
) -> bool:
    leaf = block_leaf(field_elements, bundle.site_id, block_index)
    return verify_merkle_proof(leaf, proof, block_index, bundle.root)
