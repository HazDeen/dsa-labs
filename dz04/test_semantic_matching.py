"""Проверка инвариантов и сравнение с независимыми эталонами."""

import math
import random

import numpy as np
import pytest

from dz04.semantic_matching import (
    BucketHashTable,
    LSHIndex,
    exact_top_k,
    lsh_signature,
    normalize_rows,
    random_hyperplanes,
    recall_at_k,
)


def reference_cosine(query, vector):
    dot = math.fsum(q * v for q, v in zip(query, vector))
    return dot / (math.hypot(*query) * math.hypot(*vector))


def test_normalization():
    assert normalize_rows(np.array([[3.0, 4.0]])).tolist() == [[0.6, 0.8]]
    with pytest.raises(ValueError):
        normalize_rows(np.array([[0.0, 0.0]]))


def test_exact_boundaries_and_tie():
    query = np.array([1.0, 0.0])
    base = normalize_rows(np.array([[0, 1], [2, 0], [5, 0], [-1, 0]]))
    assert exact_top_k(query, base[:0], 10) == []
    assert exact_top_k(query, base[:1], 1) == [0]
    assert exact_top_k(query, base, 10) == [1, 2, 0, 3]
    assert exact_top_k(query, base, 1) == [1]
    assert exact_top_k(query, base, 0) == []


def test_signature_signs_and_positive_scaling():
    planes = np.array([[1, 0], [0, 1], [0, -1]])
    vector = np.array([-2, 0])
    assert lsh_signature(vector, planes) == 0b110
    assert lsh_signature(vector * 3, planes) == 0b110
    assert lsh_signature(-vector, planes) == 0b111


def test_hash_table_collisions_against_dict():
    slots = 8
    table = BucketHashTable(slots)
    reference = {}
    rng = random.Random(42)
    for index in range(300):
        key = rng.randrange(64)
        reference.setdefault(key, []).append(index)
        table.add(key, index)

    assert sum(len(indices) for chain in table._slots for _, indices in chain) == 300
    for slot, chain in enumerate(table._slots):
        assert all(key % slots == slot for key, _ in chain)
        assert len({key for key, _ in chain}) == len(chain)
    for key in range(65):
        assert list(table.get(key)) == reference.get(key, [])


def test_lsh_empty_and_short_buckets():
    planes = np.array([[1.0, 0.0], [0.0, 1.0]])
    base = normalize_rows(np.array([[1, 1], [-1, 1], [2, 2], [-1, -1]]))
    index = LSHIndex(base, planes)
    assert index.top_k(base[0], 10) == [0, 2]
    assert index.top_k(base[0], 1) == [0]
    assert index.top_k(base[0], 0) == []
    assert index.top_k(-base[1], 10) == []
    assert LSHIndex(base[:0], planes).top_k(base[0], 10) == []


def test_exact_and_lsh_against_references_on_200_inputs():
    rng = np.random.default_rng(42)
    planes_rng = random.Random(42)
    for _ in range(200):
        size, dim = map(int, rng.integers([1, 2], [81, 13]))
        k = int(rng.integers(1, size + 3))
        m = int(rng.integers(1, 9))
        data = rng.normal(size=(size + 1, dim))
        query, *base = data
        unit_data = normalize_rows(data)
        unit_query, unit_base = unit_data[0], unit_data[1:]
        ranking = sorted(range(size), key=lambda i: (-reference_cosine(query, base[i]), i))

        exact = exact_top_k(unit_query, unit_base, k)
        assert exact == ranking[:k]

        planes = random_hyperplanes(m, dim, planes_rng)
        assert planes.shape == (m, dim)

        def reference_bits(vector):
            return tuple(math.fsum(a * b for a, b in zip(plane, vector)) >= 0
                         for plane in planes)

        query_bits = reference_bits(query)
        candidate_ids = [i for i in range(size) if reference_bits(base[i]) == query_bits]
        index = LSHIndex(unit_base, planes)
        approx = index.top_k(unit_query, k)
        assert list(index.candidates(unit_query)) == candidate_ids
        assert approx == [i for i in ranking if i in candidate_ids][:k]
        expected_hits = len(set(exact) & set(candidate_ids))
        assert recall_at_k(exact, approx) == expected_hits / len(exact)


@pytest.mark.parametrize(("exact", "approx", "expected"), [
    ([1, 2, 3, 4], [4, 3, 2, 1], 1.0),
    ([1, 2, 3, 4], [1, 9, 1, 2], 0.5),
    ([1, 2, 3, 4], [], 0.0),
    ([], [], 1.0),
])
def test_recall_at_k(exact, approx, expected):
    assert recall_at_k(exact, approx) == expected
