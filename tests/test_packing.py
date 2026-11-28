import pytest

from biozk.packing import (
    BASES_PER_ELEMENT,
    BN254_P,
    InvalidBaseError,
    decode_sequence,
    element_count,
    encode_sequence,
    encode_with_length,
    encode_variants,
    tokenize_kmers,
)


def test_roundtrip_random_lengths():
    import random

    rng = random.Random(7)
    for length in [1, 5, 63, 126, 127, 128, 253, 254, 381, 1000]:
        seq = "".join(rng.choice("ACGT") for _ in range(length))
        elements, n = encode_with_length(seq)
        assert n == length
        assert len(elements) == element_count(length)
        assert all(0 <= e < BN254_P for e in elements)
        assert decode_sequence(elements, length) == seq


def test_encoding_values():
    elements, _ = encode_with_length("A" * 126)
    assert elements == [0]
    elements, _ = encode_with_length("C" * 126)
    assert elements == [(4**126 - 1) // 3]
    elements, _ = encode_with_length("T")
    assert elements == [0b11 << (2 * 125)]
    assert all(e < BN254_P for e in elements)


def test_all_t_stays_in_field():
    elements, _ = encode_with_length("T" * 126)
    assert elements[0] < BN254_P


def test_rejects_non_acgt():
    with pytest.raises(InvalidBaseError):
        encode_sequence("ACGTN")
    with pytest.raises(InvalidBaseError):
        encode_sequence("acgtx")


def test_element_count():
    assert element_count(0) == 0
    assert element_count(1) == 1
    assert element_count(126) == 1
    assert element_count(127) == 2
    assert BASES_PER_ELEMENT == 126


def test_kmer_tokenization():
    tokens = tokenize_kmers("ACGTAC", k=4)
    assert tokens == [0b00011011, 0b01101100, 0b10110001]
    with pytest.raises(InvalidBaseError):
        tokenize_kmers("ACGN", k=2)


def test_variant_encoding_roundtrip():
    records = [(1000, "A", "G"), (250_000_000, "C", "T")]
    elements = encode_variants(records)
    for (pos, ref, alt), value in zip(records, elements):
        assert (value >> 4) == pos
        assert ((value >> 2) & 0b11) == {"A": 0, "C": 1, "G": 2, "T": 3}[ref]
        assert (value & 0b11) == {"A": 0, "C": 1, "G": 2, "T": 3}[alt]
