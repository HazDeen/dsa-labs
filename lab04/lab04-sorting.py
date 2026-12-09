from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import platform
import random
import statistics
import time
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 5
KINDS = {
    "random_wide": "Случайный, ключи 0…10⁹",
    "random_small": "Случайный, ключи 0…100",
    "sorted": "Упорядоченный",
    "reversed": "Обратный",
    "almost_sorted": "Почти упорядоченный",
}


def identity(value):
    return value


def merge(left: list, right: list, key=identity) -> list:
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result


def merge_sort(a: list, key=identity) -> list:
    if len(a) < 2:
        return list(a)
    middle = len(a) // 2
    return merge(merge_sort(a[:middle], key), merge_sort(a[middle:], key), key)


def counting_sort(a: list, key_max: int | None = None, key=identity) -> list:
    if key_max is not None and (not isinstance(key_max, int) or key_max < 0):
        raise ValueError("key_max должен быть неотрицательным целым")
    keys = [key(value) for value in a]
    if any(not isinstance(value, int) or value < 0 for value in keys):
        raise ValueError("CountingSort требует неотрицательные целые ключи")
    maximum = max(keys, default=0)
    if key_max is None:
        key_max = maximum
    if maximum > key_max:
        raise ValueError("Ключ превышает key_max")
    if not a:
        return []
    counts = [0] * (key_max + 1)
    for value in keys:
        counts[value] += 1
    for i in range(1, len(counts)):
        counts[i] += counts[i - 1]
    result = [None] * len(a)
    for i in range(len(a) - 1, -1, -1):
        value = keys[i]
        counts[value] -= 1
        result[counts[value]] = a[i]
    return result


def radix_sort_lsd(a: list, key=identity) -> list:
    keys = [key(value) for value in a]
    if any(not isinstance(value, int) or value < 0 for value in keys):
        raise ValueError("RadixSort требует неотрицательные целые ключи")
    result = list(a)
    maximum = max(keys, default=0)
    exp = 1
    while maximum // exp:
        result = counting_sort(
            result, key_max=9, key=lambda value: (key(value) // exp) % 10
        )
        exp *= 10
    return result


def sift_down(a: list, i: int, n: int, key=identity) -> None:
    while 2 * i + 1 < n:
        child = 2 * i + 1
        if child + 1 < n and key(a[child]) < key(a[child + 1]):
            child += 1
        if key(a[i]) >= key(a[child]):
            return
        a[i], a[child] = a[child], a[i]
        i = child


def heap_sort(a: list, key=identity) -> None:
    for i in range(len(a) // 2 - 1, -1, -1):
        sift_down(a, i, len(a), key)
    for end in range(len(a) - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        sift_down(a, 0, end, key)


def load_quick_sort():
    path = ROOT / "lab03" / "lab03-sorting.py"
    spec = importlib.util.spec_from_file_location("lab03_sorting", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.quick_sort


quick_sort = load_quick_sort()


def algorithms(seed: int) -> dict:
    rng = random.Random(seed)
    return {
        "merge_sort": merge_sort,
        "counting_sort": counting_sort,
        "radix_sort_lsd": radix_sort_lsd,
        "heap_sort": heap_sort,
        "quick_sort": lambda a: quick_sort(a, rng),
        "sorted": sorted,
    }


def self_check(seed: int) -> None:
    rng = random.Random(seed)
    cases = [[], [7], [0], [2, 1], [1, 2], [5] * 50,
             list(range(80)), list(range(80, -1, -1)),
             [100, 1, 10, 0, 100, 99, 9], [21, 11, 22, 12]]
    cases += [
        [rng.randrange(1_000) for _ in range(rng.randrange(100))]
        for _ in range(300)
    ]
    for a in cases:
        original = list(a)
        for name, fn in algorithms(seed).items():
            buf = list(a)
            result = fn(buf)
            if name == "heap_sort":
                assert result is None
                result = buf
            else:
                assert buf == original
            assert result == sorted(a)
            assert Counter(result) == Counter(a)
            assert all(x <= y for x, y in zip(result, result[1:]))
        assert a == original
    for _ in range(100):
        pairs = [(rng.randrange(30), i) for i in range(100)]
        expected = sorted(pairs, key=lambda pair: pair[0])
        for fn in (merge_sort, counting_sort, radix_sort_lsd):
            assert fn(pairs, key=lambda pair: pair[0]) == expected
        buf = list(pairs)
        heap_sort(buf, key=lambda pair: pair[0])
        assert [p[0] for p in buf] == [p[0] for p in expected]
        assert Counter(buf) == Counter(pairs)
    assert merge([(1, "a"), (2, "b")], [(1, "c"), (2, "d")],
                 key=lambda pair: pair[0]) == [
                     (1, "a"), (1, "c"), (2, "b"), (2, "d")
                 ]
    for fn in (merge_sort, quick_sort):
        assert fn([-3, 2, -3, 0]) == [-3, -3, 0, 2]
    signed = [-3, 2, -3, 0]
    heap_sort(signed)
    assert signed == [-3, -3, 0, 2]
    for fn in (counting_sort, radix_sort_lsd):
        for bad in ([-1, 0], [1.5], ["1"]):
            try:
                fn(bad)
            except ValueError:
                pass
            else:
                raise AssertionError("Некорректный ключ принят")
    for a, bound in (([3], 2), ([0], -1), ([0], 1.5)):
        try:
            counting_sort(a, key_max=bound)
        except ValueError:
            pass
        else:
            raise AssertionError("Некорректная граница принята")
    assert counting_sort([3, 0, 3], key_max=3) == [0, 3, 3]
    assert radix_sort_lsd([10**18, 0, 10**18 - 1]) == [0, 10**18 - 1, 10**18]
    for n in range(100):
        a = [rng.randrange(100) for _ in range(n)]
        for i in range(n // 2 - 1, -1, -1):
            sift_down(a, i, n)
        assert all(a[(i - 1) // 2] >= a[i] for i in range(1, n))
    print("Проверки пройдены: 310 входов × 6 алгоритмов; 100 тестов "
          "стабильности × 3; куча, отрицательные и ошибочные ключи.", flush=True)


def make_datasets(rng: random.Random, n: int) -> dict[str, list[int]]:
    almost = list(range(n))
    for _ in range(max(1, n // 100)):
        i, j = rng.randrange(n), rng.randrange(n)
        almost[i], almost[j] = almost[j], almost[i]
    return {
        "random_wide": [rng.randint(0, 10**9) for _ in range(n)],
        "random_small": [rng.randint(0, 100) for _ in range(n)],
        "sorted": list(range(n)),
        "reversed": list(range(n, 0, -1)),
        "almost_sorted": almost,
    }


def bench(fn, data: list[int]) -> float:
    fn(list(data))
    times = []
    for _ in range(REPEATS):
        buf = list(data)
        start = time.perf_counter()
        fn(buf)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def run_benchmarks(seed: int) -> list[dict]:
    rng = random.Random(seed)
    datasets = {n: make_datasets(rng, n) for n in SIZES}
    functions = algorithms(seed)
    rows = []
    for n, inputs in datasets.items():
        for kind, data in inputs.items():
            for name, fn in functions.items():
                skipped = name == "counting_sort" and kind == "random_wide"
                rows.append({
                    "algorithm": name, "n": n, "kind": kind,
                    "seconds": "" if skipped else bench(fn, data),
                    "key_min": min(data), "key_max": max(data),
                    "status": "skipped_key_range" if skipped else "ok",
                })
        print(f"Замеры n={n} завершены.", flush=True)
    return rows


def save_results(rows: list[dict], output: Path, variant: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    with (output / "lab04_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    slopes = []
    for kind, title in KINDS.items():
        fig, ax = plt.subplots(figsize=(10, 6))
        for name in algorithms(30 + variant):
            points = [r for r in rows if r["kind"] == kind
                      and r["algorithm"] == name and r["status"] == "ok"]
            if not points:
                continue
            sizes = [r["n"] for r in points]
            times = [r["seconds"] for r in points]
            ax.loglog(sizes, times, "o-", label=name)
            slope = math.log(times[-1] / times[0]) / math.log(sizes[-1] / sizes[0])
            slopes.append(f"| {kind} | {name} | {slope:.2f} |")
        anchor = next(r["seconds"] for r in rows if r["kind"] == kind
                      and r["algorithm"] == "merge_sort" and r["n"] == SIZES[0])
        for label, values in (
            ("n", SIZES), ("n log₂ n", [n * math.log2(n) for n in SIZES])
        ):
            ax.loglog(SIZES, [anchor * v / values[0] for v in values],
                      "--", label=label, alpha=0.5)
        ax.set(xlabel="Размер n", ylabel="Медиана времени, с", title=title)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / f"lab04_{kind}.png", dpi=160)
        plt.close(fig)
    lines = [
        "# Результаты эксперимента лабораторной №4", "",
        f"Вариант {variant}; seed = {30 + variant}. "
        f"Python {platform.python_version()}; "
        f"{platform.platform()}; CPU: {platform.processor() or platform.machine()}.",
        "", "Время для n = 100 000 (секунды, медиана пяти повторов):", "",
        "| Распределение | Алгоритм | Время, с |",
        "| --- | --- | ---: |",
    ]
    for r in rows:
        if r["n"] == SIZES[-1]:
            value = (
                f'{r["seconds"]:.6f}'
                if r["status"] == "ok" else "пропуск: диапазон"
            )
            lines.append(f'| {r["kind"]} | {r["algorithm"]} | {value} |')
    lines += ["", "Наклоны между крайними точками: "
              "log(t₂/t₁) / log(n₂/n₁).", "",
              "| Распределение | Алгоритм | Наклон |", "| --- | --- | ---: |", *slopes]
    for kind, title in KINDS.items():
        lines += ["", f"![{title}](lab04_{kind}.png)"]
    (output / "lab04_measurements.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="ЛР №4: четыре сортировки")
    parser.add_argument("--variant", type=int, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    seed = 30 + args.variant
    self_check(seed)
    if not args.check_only:
        save_results(run_benchmarks(seed), ROOT / "reports", args.variant)
        print("CSV, графики и таблицы сохранены в reports.")


if __name__ == "__main__":
    main()
