from __future__ import annotations

import argparse
import bisect
import csv
import math
import random
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple


SIZES = (1_000, 3_000, 10_000, 30_000, 100_000)
REPEATS = 5
N_KEYS = 200
REPORTS = Path(__file__).resolve().parents[1] / "reports"
DISTRIBUTIONS = {
    "uniform": "Равномерное",
    "exponential": "Экспоненциальное",
}
QUERY_TYPES = {"present": "ключ есть", "absent": "ключа нет"}
Search = Callable[[list[int], int], tuple[int, int]]


def linear_search(a: list[int], key: int) -> tuple[int, int]:
    for comparisons, value in enumerate(a, start=1):
        if value == key:
            return comparisons - 1, comparisons
    return -1, len(a)


def binary_search(a: list[int], key: int) -> tuple[int, int]:
    lo, hi = 0, len(a) - 1
    comparisons = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        value = a[mid]
        comparisons += 1
        if value == key:
            return mid, comparisons
        comparisons += 1
        if value < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, comparisons


def interpolation_search(a: list[int], key: int) -> tuple[int, int]:
    lo, hi = 0, len(a) - 1
    comparisons = 0
    while lo <= hi:
        low, high = a[lo], a[hi]
        comparisons += 1
        if key < low:
            break
        comparisons += 1
        if key > high:
            break
        if low == high:
            return lo, comparisons

        mid = lo + (key - low) * (hi - lo) // (high - low)
        value = a[mid]
        comparisons += 1
        if value == key:
            return mid, comparisons
        comparisons += 1
        if value < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, comparisons


ALGORITHMS = {
    "linear": linear_search,
    "binary": binary_search,
    "interpolation": interpolation_search,
}
ALGORITHM_LABELS = {
    "linear": "Линейный",
    "binary": "Бинарный",
    "interpolation": "Интерполяционный",
}


def make_dataset(n: int, distribution: str, rng: random.Random) -> list[int]:
    if distribution == "uniform":
        return sorted(rng.randint(0, 10 * n) for _ in range(n))
    if distribution == "exponential":
        return sorted(int(rng.expovariate(1.0 / 1000.0)) for _ in range(n))
    raise ValueError(f"Неизвестное распределение: {distribution!r}")


def pick_keys(
    a: list[int], rng: random.Random, count: int, present: bool
) -> list[int]:
    if present:
        return rng.choices(a, k=count)

    low, high = a[0], a[-1]
    values = set(a)
    if len(values) == high - low + 1:
        return rng.choices((low - 1, high + 1), k=count)

    keys = []
    while len(keys) < count:
        key = rng.randint(low, high)
        if key not in values:
            keys.append(key)
    return keys


def check_case(a: list[int], key: int) -> None:
    present = key in a
    first = bisect.bisect_left(a, key)
    assert present == (first < len(a) and a[first] == key)
    if present:
        assert first == a.index(key)
    for name, search in ALGORITHMS.items():
        index, comparisons = search(a, key)
        if present:
            assert 0 <= index < len(a) and a[index] == key, (name, a, key)
        else:
            assert index == -1, (name, a, key)
        assert (comparisons > 0 if a else comparisons == 0), (name, a, key)
        if name == "linear":
            assert index == (first if present else -1)
            assert comparisons == (first + 1 if present else len(a))


def self_check(seed: int) -> None:
    for a, keys in (
        ([], [0]),
        ([7], [3, 7, 9]),
        ([-2, 4], [-3, -2, 0, 4, 5]),
        ([-5, 3, 3, 5, 8, 13, 21], [-6, -5, 3, 4, 21, 22]),
        ([7, 7, 7], [6, 7, 8]),
        ([0, 1, 2, 3, 1000], [3, 4, 1000]),
        ([-10**100, 0, 10**100], [-1, 0, 1, 10**100]),
    ):
        for key in keys:
            check_case(a, key)

    assert binary_search([1, 3, 5], 3) == (1, 1)
    assert binary_search([1, 3, 5], 4) == (-1, 4)
    assert interpolation_search([7, 7], 7) == (0, 2)
    assert interpolation_search([7, 7], 6) == (-1, 1)
    assert interpolation_search([7, 7], 8) == (-1, 2)
    assert interpolation_search([0, 10, 20], 10) == (1, 3)
    assert interpolation_search([0, 1, 2, 3, 1000], 3) == (3, 15)

    rng = random.Random(seed)
    for _ in range(600):
        a = sorted(rng.randint(-30, 30) for _ in range(rng.randrange(81)))
        check_case(a, rng.randint(-35, 35))
        if a:
            check_case(a, rng.choice(a))
    print("Проверки пройдены, включая 600 случайных массивов.")


class Measurement(NamedTuple):
    distribution: str
    n: int
    query_type: str
    algorithm: str
    mean_comparisons: float
    time_us: float


def bench(
    search: Search, a: list[int], keys: list[int]
) -> tuple[float, float]:
    mean_comparisons = statistics.mean(search(a, key)[1] for key in keys)
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        for key in keys:
            search(a, key)
        times.append(time.perf_counter() - start)
    time_us = statistics.median(times) * 1_000_000 / len(keys)
    return mean_comparisons, time_us


def run_benchmarks(seed: int) -> list[Measurement]:
    rng = random.Random(seed)
    results = []
    print(
        f"{'n':>8}  {'ключ':<10} {'алгоритм':<17}"
        f" {'сравнений':>12} {'мкс':>10}"
    )
    for distribution, label in DISTRIBUTIONS.items():
        print(f"\n{label} распределение")
        for n in SIZES:
            a = make_dataset(n, distribution, rng)
            for query_type, query_label in QUERY_TYPES.items():
                keys = pick_keys(
                    a, rng, N_KEYS, present=query_type == "present"
                )
                for name, search in ALGORITHMS.items():
                    comparisons, time_us = bench(search, a, keys)
                    results.append(
                        Measurement(
                            distribution, n, query_type, name,
                            comparisons, time_us,
                        )
                    )
                    print(
                        f"{n:>8}  {query_label:<10}"
                        f" {ALGORITHM_LABELS[name]:<17}"
                        f" {comparisons:>12.2f} {time_us:>10.3f}",
                        flush=True,
                    )
    return results


def save_plot(
    results: list[Measurement],
    metric: str,
    label: str,
    filename: str,
    *,
    log_sizes: bool = False,
) -> None:
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    algorithms = ("binary", "interpolation") if log_sizes else ALGORITHMS
    styles = {"linear": "C0^-", "binary": "C1s--", "interpolation": "C2o-"}
    for row, distribution in enumerate(DISTRIBUTIONS):
        for col, (query_type, query_label) in enumerate(QUERY_TYPES.items()):
            ax = axes[row, col]
            for name in algorithms:
                points = [
                    result
                    for result in results
                    if result.distribution == distribution
                    and result.query_type == query_type
                    and result.algorithm == name
                ]
                x = [point.n for point in points]
                if log_sizes:
                    x = [math.log2(n) for n in x]
                ax.plot(
                    x, [getattr(point, metric) for point in points],
                    styles[name], label=ALGORITHM_LABELS[name],
                )

            if not log_sizes:
                ax.set(xscale="log", yscale="log")
                ax.set_xticks(SIZES, [f"{n // 1000} тыс." for n in SIZES])
            ax.set(
                title=f"{DISTRIBUTIONS[distribution]} · {query_label}",
                xlabel="log₂ n" if log_sizes else "Размер массива n",
                ylabel=label,
            )
            ax.grid(alpha=0.25, which="both")
            ax.legend()
    fig.savefig(REPORTS / filename, dpi=150)
    plt.close(fig)


def save_results(results: list[Measurement]) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    csv_path = REPORTS / "lab06_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(Measurement._fields)
        writer.writerows(results)
    save_plot(
        results, "mean_comparisons", "Среднее число сравнений",
        "lab06_comparisons.png",
    )
    time_label = "Время одного поиска, мкс"
    save_plot(results, "time_us", time_label, "lab06_time.png")
    save_plot(
        results, "time_us", time_label, "lab06_time_log2.png", log_sizes=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Лабораторная №6. Сравнение поисков."
    )
    parser.add_argument(
        "--variant", type=int, default=12, help="номер варианта"
    )
    parser.add_argument(
        "--check-only", action="store_true", help="только самопроверка"
    )
    args = parser.parse_args()
    seed = 30 + args.variant
    print(f"Вариант {args.variant}, seed = {seed}.")
    self_check(seed)
    if not args.check_only:
        save_results(run_benchmarks(seed))
        print(f"Замеры и графики сохранены в {REPORTS}")


if __name__ == "__main__":
    main()
