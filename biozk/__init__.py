"""BioZK-Vault: Stage 1 scaffold.

Verifiable, privacy-preserving federated fine-tuning of genomic
foundation models. Stage 1 implements the auditable non-ZK reference
semantics that the future Halo2 circuits must match exactly:

- 2-bit DNA packing into BN254 base-field elements (127 bases/element)
- Signed cohort manifests + Merkle provenance over genome blocks
- Integer/fixed-point quantized LoRA head with bounded SGD updates
- Masked federated aggregation with integrity gate

Every numeric operation here is integer-exact so that the circuit
(CIRCUIT_SPEC.md) can be proven equivalent by construction.
"""

__version__ = "0.1.0"
