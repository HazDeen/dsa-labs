"""Итеративный QuickSort с трёхчастным разбиением и случайным pivot."""

import random


def quicksort(data: list[int], rng: random.Random | None = None) -> list[int]:
    """Вернуть отсортированную копию с возможностью задать генератор pivot."""
    if rng is None:
        rng = random.Random()
    result = data.copy()
    pending = [(0, len(result) - 1)]
    while pending:
        lo, hi = pending.pop()
        while lo < hi:
            pivot = result[rng.randint(lo, hi)]
            lt, i, gt = lo, lo, hi
            # [lo, lt) < pivot, [lt, i) == pivot, (gt, hi] > pivot.
            while i <= gt:
                if result[i] < pivot:
                    result[lt], result[i] = result[i], result[lt]
                    lt += 1
                    i += 1
                elif result[i] > pivot:
                    result[i], result[gt] = result[gt], result[i]
                    gt -= 1
                else:
                    i += 1

            # Меньшую часть обрабатываем сразу, большую откладываем.
            if lt - lo < hi - gt:
                if gt + 1 < hi:
                    pending.append((gt + 1, hi))
                hi = lt - 1
            else:
                if lo < lt - 1:
                    pending.append((lo, lt - 1))
                lo = gt + 1
    return result
