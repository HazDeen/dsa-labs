import argparse
import csv
import random
import statistics
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from dz01.corrected import quicksort as corrected
from dz01.original import quicksort as original

Sort = Callable[[list[int]], list[int]]
SIZES = (125, 250, 500, 1000, 2000, 4000, 8000)
REPEATS = 5
OUTPUT = Path(__file__).resolve().parents[1] / "reports" / "dz01_results.csv"


def violations(sort: Sort, data: list[int]) -> list[str]:
    input_copy = data.copy()
    expected = sorted(input_copy)
    try:
        result = sort(data)
    except RecursionError:
        return ["RecursionError"]
    problems = []
    if any(a > b for a, b in zip(result, result[1:])):
        problems.append("порядок")
    if Counter(result) != Counter(input_copy):
        problems.append("мультимножество")
    if result != expected:
        problems.append("sorted()")
    if input_copy != data or result is data:
        problems.append("контракт копирования")
    return problems


def verify(seed: int, implementations: dict[str, Sort]) -> None:
    rng = random.Random(seed)
    representative = (
        ("пустой", []), ("один элемент", [7]), ("два разных", [2, -1]),
        ("два равных", [5, 5]), ("все равны", [3] * 100),
        ("возрастающий", list(range(25))),
        ("убывающий", list(range(24, -1, -1))),
        ("случайный с отрицательными и дублями",
         [-4, -4] + [rng.randint(-30, 30) for _ in range(60)]),
    )
    samples_rng = random.Random(seed)
    samples = [[samples_rng.randint(-30, 30) for _ in range(samples_rng.randrange(201))]
               for _ in range(300)]
    for name, sort in implementations.items():
        print(f"\n{name}:")
        failed_cases = []
        for label, data in representative:
            problems = violations(sort, data.copy())
            if problems:
                failed_cases.append(label)
            print(f"  {label}: {', '.join(problems) or 'OK'}")
        failures = [
            (i, problems)
            for i, data in enumerate(samples)
            if (problems := violations(sort, data.copy()))
        ]
        counts = Counter(problem for _, problems in failures for problem in problems)
        print(f"  случайные: {len(failures)}/{len(samples)} с расхождениями, {dict(counts)}")
        if failures:
            number = failures[0][0]
            print(f"  первый случай #{number + 1}: вход {len(samples[number])}, "
                  f"выход {len(sort(samples[number].copy()))} элементов")
        if name == "corrected" and (failed_cases or failures):
            raise AssertionError("Исправление не прошло верификацию")


def bench(sort: Sort, data: list[int]) -> float | None:
    try:
        sort(data)
        times = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            result = sort(data)
            times.append(time.perf_counter() - start)
        if result != sorted(data):
            raise AssertionError("На входах для бенчмарка должны совпадать перестановки")
        return statistics.median(times) * 1000
    except RecursionError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    seed = 30 + args.variant

    pivot_rng = random.Random(seed)

    def sort_corrected(data: list[int]) -> list[int]:
        return corrected(data, pivot_rng)

    implementations = {"original": original, "corrected": sort_corrected}
    verify(seed, implementations)

    rng = random.Random(seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("n", "input", "version", "median_ms", "status"))
        for size in SIZES:
            random_data = rng.sample(range(-size * 10, size * 10), size)
            ordered = sorted(random_data)
            for kind, data in (("random", random_data), ("sorted", ordered),
                               ("reversed", ordered[::-1])):
                for name, sort in implementations.items():
                    duration = bench(sort, data)
                    if duration is None:
                        if name == "corrected":
                            raise AssertionError("Переполнение стека в исправленной версии")
                        writer.writerow((size, kind, name, "", "RecursionError"))
                    else:
                        writer.writerow((size, kind, name, f"{duration:.6f}", "ok"))
    print(f"\nЗамеры: {args.output}")


if __name__ == "__main__":
    main()
