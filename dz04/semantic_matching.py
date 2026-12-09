"""Точный и приближённый поиск вакансий по косинусной близости."""

from __future__ import annotations

import heapq
import random
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Vectors = NDArray[np.float64]


def normalize_rows(vectors: Vectors) -> Vectors:
    """Единичные векторы для косинусной близости; нулевые строки недопустимы."""
    norms = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Нормы векторов должны быть конечными и положительными")
    return vectors / norms[:, None]


def _top_k(scores: Vectors, indices: Sequence[int], k: int) -> list[int]:
    """Мини-куча хранит k лучших пар (близость, минус индекс строки)."""
    heap: list[tuple[float, int]] = []
    for index, score in zip(indices, scores):
        entry = (float(score), -index)
        if len(heap) < k:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)
    return [-neg_index for _, neg_index in sorted(heap, reverse=True)]


def exact_top_k(query: Vectors, vacancies: Vectors, k: int) -> list[int]:
    """Просканировать все вакансии. Запрос и строки базы нормализованы заранее."""
    if k <= 0 or len(vacancies) == 0:
        return []
    scores = np.einsum("ij,j->i", vacancies, query)
    return _top_k(scores, range(len(vacancies)), k)


def random_hyperplanes(m: int, dim: int, rng: random.Random) -> Vectors:
    """Нормали независимых случайных гиперплоскостей через начало координат."""
    return np.array([[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(m)])


def lsh_signature(vector: Vectors, planes: Vectors) -> int:
    """Бит i равен единице, если скалярное произведение неотрицательно."""
    signature = 0
    for bit, projection in enumerate(planes @ vector):
        if projection >= 0:
            signature |= 1 << bit
    return signature


class BucketHashTable:
    """Массив слотов с цепочками пар (подпись, список индексов вакансий)."""

    def __init__(self, n_slots: int) -> None:
        if n_slots < 1:
            raise ValueError("Хеш-таблице нужен хотя бы один слот")
        self._slots: list[list[tuple[int, list[int]]]] = [[] for _ in range(n_slots)]

    def _slot_index(self, signature: int) -> int:
        return signature % len(self._slots)

    def add(self, signature: int, index: int) -> None:
        chain = self._slots[self._slot_index(signature)]
        for key, indices in chain:
            if key == signature:
                indices.append(index)
                return
        chain.append((signature, [index]))

    def get(self, signature: int) -> Sequence[int]:
        """Получить кандидатов в порядке добавления. Вызывающий их не меняет."""
        for key, indices in self._slots[self._slot_index(signature)]:
            if key == signature:
                return indices
        return ()


class LSHIndex:
    """Индекс по одной подписи. Косинус считается только внутри её бакета."""

    def __init__(self, vacancies: Vectors, planes: Vectors) -> None:
        self.vacancies = vacancies
        self.planes = planes
        n_slots = min(1 << len(planes), max(1, len(vacancies)))
        self._table = BucketHashTable(n_slots)
        for index, vector in enumerate(vacancies):
            self._table.add(lsh_signature(vector, planes), index)

    def candidates(self, query: Vectors) -> Sequence[int]:
        return self._table.get(lsh_signature(query, self.planes))

    def top_k(self, query: Vectors, k: int) -> list[int]:
        if k <= 0:
            return []
        indices = self.candidates(query)
        if not indices:
            return []
        scores = np.einsum("ij,j->i", self.vacancies[indices, :], query)
        return _top_k(scores, indices, k)


def recall_at_k(exact_ids: Sequence[int], approx_ids: Sequence[int]) -> float:
    """Доля восстановленных точных соседей. При пустом эталоне полагаем 1."""
    if not exact_ids:
        return 1.0
    return sum(index in approx_ids for index in exact_ids) / len(exact_ids)
