"""2-bit DNA packing into finite field elements and k-mer tokenization.

Encoding: A->0b00, C->0b01, G->0b10, T->0b11.

126 bases (252 bits) are packed per BN254 base-field element, not 254:
2^254 - 1 exceeds p, so a fully-packed element could wrap around the
field for sequences whose top two lanes are 0b11. Using 252 bits keeps
every packed element strictly below p with no rejection sampling and a
single range-check constraint in the circuit.
"""

BN254_P = (
    21888242871839275222246405745257275088696311157297823662689037894645226208583
)
BASES_PER_ELEMENT = 126

_BASE_TO_BITS = {"A": 0, "C": 1, "G": 2, "T": 3}
_BITS_TO_BASE = {v: k for k, v in _BASE_TO_BITS.items()}


class InvalidBaseError(ValueError):
    pass


def sanitize_sequence(seq: str) -> str:
    """Uppercase and verify the sequence contains only ACGT."""
    upper = seq.upper().replace(" ", "")
    for i, ch in enumerate(upper):
        if ch not in _BASE_TO_BITS:
            raise InvalidBaseError(f"non-ACGT character {ch!r} at index {i}")
    return upper


def _pack_chunk(chunk: str) -> int:
    value = 0
    for ch in chunk:
        value = (value << 2) | _BASE_TO_BITS[ch]
    return value


def encode_sequence(seq: str) -> list[int]:
    """Encode an ACGT string into BN254 field elements, 126 bases each.

    The first base of a chunk occupies the most significant 2-bit lane.
    The final (partial) chunk is left-aligned identically; the decode
    function recovers exact length from the returned metadata-free list
    only if the caller tracks length separately (see encode_with_length).
    """
    seq = sanitize_sequence(seq)
    elements = []
    for i in range(0, len(seq), BASES_PER_ELEMENT):
        chunk = seq[i : i + BASES_PER_ELEMENT]
        value = _pack_chunk(chunk) << (2 * (BASES_PER_ELEMENT - len(chunk)))
        elements.append(value)
    return elements


def encode_with_length(seq: str) -> tuple[list[int], int]:
    """Encode and return (field_elements, sequence_length)."""
    seq = sanitize_sequence(seq)
    return encode_sequence(seq), len(seq)


def decode_sequence(elements: list[int], length: int) -> str:
    """Inverse of encode_with_length."""
    if length < 0 or length > len(elements) * BASES_PER_ELEMENT:
        raise ValueError("length inconsistent with number of field elements")
    bases = []
    remaining = length
    for value in elements:
        if value >= BN254_P:
            raise ValueError("element outside BN254 base field")
        take = min(BASES_PER_ELEMENT, remaining)
        chunk_bits = take * 2
        chunk_value = value >> (2 * (BASES_PER_ELEMENT - take)) if take < BASES_PER_ELEMENT else value
        if chunk_value >> chunk_bits:
            raise ValueError("packed lane overflow in element")
        chunk = []
        for shift in range(chunk_bits - 2, -1, -2):
            chunk.append(_BITS_TO_BASE[(chunk_value >> shift) & 0b11])
        bases.extend(chunk)
        remaining -= take
    if remaining != 0:
        raise ValueError("length exceeds packed content")
    return "".join(bases)


def element_count(sequence_length: int) -> int:
    """Number of field elements needed for a given sequence length."""
    if sequence_length < 0:
        raise ValueError("negative length")
    return (sequence_length + BASES_PER_ELEMENT - 1) // BASES_PER_ELEMENT


def tokenize_kmers(seq: str, k: int = 6) -> list[int]:
    """Tokenize into overlapping k-mers, each mapped to an integer in [0, 4^k).

    These token ids are the lookup-table inputs of the k-mer gate in the
    circuit spec (docs/CIRCUIT_SPEC.md).
    """
    if k < 1 or k > 15:
        raise ValueError("k must be in [1, 15] to stay in uint32 range")
    seq = sanitize_sequence(seq)
    tokens = []
    for i in range(0, len(seq) - k + 1):
        token = 0
        for ch in seq[i : i + k]:
            token = (token << 2) | _BASE_TO_BITS[ch]
        tokens.append(token)
    return tokens


def encode_variants(records: list[tuple[int, str, str]]) -> list[int]:
    """Encode (position, ref_allele, alt_allele) VCF-like records.

    Each record occupies exactly one field element:
      value = pos * 2^4 + ref_code * 2^2 + alt_code
    Valid for positions < 2^250 (all human chromosomes qualify).
    """
    elements = []
    for pos, ref, alt in records:
        if len(ref) != 1 or len(alt) != 1:
            raise ValueError("only SNV records supported in Stage 1")
        if ref.upper() not in _BASE_TO_BITS or alt.upper() not in _BASE_TO_BITS:
            raise InvalidBaseError("allele must be ACGT")
        if pos < 0 or pos >= 1 << 250:
            raise ValueError("position out of range")
        value = (pos << 4) | (_BASE_TO_BITS[ref.upper()] << 2) | _BASE_TO_BITS[alt.upper()]
        elements.append(value)
    return elements
