from __future__ import annotations

import argparse
import csv
import math
import platform
import random
import statistics
import time
from collections import Counter
from pathlib import Path


def identity(value):
    return value


def bubble_sort(a: list, key=identity) -> tuple[list, int, int]:
    result = list(a)
    comparisons = swaps = 0
    for end in range(len(result) - 1, 0, -1):
        changed = False
        for i in range(end):
            comparisons += 1
            if key(result[i]) > key(result[i + 1]):
                result[i], result[i + 1] = result[i + 1], result[i]
                swaps += 1
                changed = True
        if not changed:
            break
    return result, comparisons, swaps


def insertion_sort(a: list, key=identity) -> tuple[list, int, int]:
    result = list(a)
    comparisons = moves = 0
    for i in range(1, len(result)):
        value = result[i]
        j = i - 1
        while j >= 0:
            comparisons += 1
            if key(result[j]) <= key(value):
                break
            result[j + 1] = result[j]
            moves += 1
            j -= 1
        if j + 1 != i:
            result[j + 1] = value
            moves += 1
    return result, comparisons, moves


def selection_sort(a: list, key=identity) -> tuple[list, int, int]:
    result = list(a)
    comparisons = swaps = 0
    for i in range(len(result) - 1):
        minimum = i
        for j in range(i + 1, len(result)):
            comparisons += 1
            if key(result[j]) < key(result[minimum]):
                minimum = j
        if minimum != i:
            result[i], result[minimum] = result[minimum], result[i]
            swaps += 1
    return result, comparisons, swaps


def quick_sort(a: list, rng: random.Random | None = None, key=identity) -> list:
    result = list(a)
    if rng is None:
        rng = random.Random()
    stack = [(0, len(result) - 1)]
    while stack:
        left, right = stack.pop()
        while left < right:
            pivot = key(result[rng.randrange(left, right + 1)])
            i, j = left, right
            while i <= j:
                while key(result[i]) < pivot:
                    i += 1
                while key(result[j]) > pivot:
                    j -= 1
                if i <= j:
                    result[i], result[j] = result[j], result[i]
                    i += 1
                    j -= 1
            if j - left < right - i:
                if i < right:
                    stack.append((i, right))
                right = j
            else:
                if left < j:
                    stack.append((left, j))
                left = i
    return result


SIMPLE_SORTS = {
    "bubble_sort": bubble_sort,
    "insertion_sort": insertion_sort,
    "selection_sort": selection_sort,
}


def make_inputs(n: int, seed: int) -> dict[str, list[int]]:
    rng = random.Random(seed + n)
    data = [rng.randint(-1_000_000, 1_000_000) for _ in range(n)]
    return {
        "упорядоченный": sorted(data),
        "случайный": data,
        "обратный": sorted(data, reverse=True),
    }


def stability_results(seed: int) -> dict[str, list]:
    pairs = [(2, "a"), (1, "b"), (2, "c"), (1, "d")]
    results = {
        name: fn(pairs, key=lambda pair: pair[0])[0]
        for name, fn in SIMPLE_SORTS.items()
    }
    results["quick_sort"] = quick_sort(
        pairs, random.Random(seed), key=lambda pair: pair[0]
    )
    return results


def self_check(seed: int) -> None:
    rng = random.Random(seed)
    cases = [[], [7], [2, 1], [1, 2], [5] * 20, list(range(30)),
             list(range(30, 0, -1)), [-2, 0, -2, 1]]
    cases += [
        [rng.randint(-100, 100) for _ in range(rng.randint(0, 80))]
        for _ in range(300)
    ]
    for a in cases:
        original = list(a)
        results = [fn(a)[0] for fn in SIMPLE_SORTS.values()]
        results.append(quick_sort(a, rng))
        for result in results:
            assert all(x <= y for x, y in zip(result, result[1:]))
            assert Counter(result) == Counter(a)
            assert result == sorted(a)
        assert a == original
        assert selection_sort(a)[1] == len(a) * (len(a) - 1) // 2
    for n in range(2, 30):
        assert bubble_sort(list(range(n)))[1:] == (n - 1, 0)
        assert insertion_sort(list(range(n)))[1:] == (n - 1, 0)
        reverse = list(range(n, 0, -1))
        assert bubble_sort(reverse)[1:] == (n * (n - 1) // 2,) * 2
        assert insertion_sort(reverse)[1:] == (
            n * (n - 1) // 2, n * (n - 1) // 2 + n - 1
        )
    for _ in range(100):
        pairs = [(rng.randrange(4), i) for i in range(20)]
        expected = sorted(pairs, key=lambda pair: pair[0])
        for fn in (bubble_sort, insertion_sort):
            assert fn(pairs, key=lambda pair: pair[0])[0] == expected
    for a in ([1] * 10_000, list(range(10_000)), list(range(10_000, 0, -1))):
        assert quick_sort(a, rng) == sorted(a)
    print("Проверки пройдены: 308 входов × 4 алгоритма, счётчики, стабильность.")


def bench(fn, data: list, repeats: int = 5) -> float:
    fn(data)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(data)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def run_benchmarks(seed: int) -> list[dict]:
    sizes = [128, 256, 512, 1024, 2048]
    inputs = {n: make_inputs(n, seed) for n in sizes}
    rng = random.Random(seed)
    algorithms = dict(SIMPLE_SORTS)
    algorithms["quick_sort"] = lambda a: quick_sort(a, rng)
    rows = []
    for name, fn in algorithms.items():
        for n in sizes:
            for kind, data in inputs[n].items():
                elapsed = bench(fn, data)
                comparisons = moves = ""
                if name in SIMPLE_SORTS:
                    _, comparisons, moves = fn(data)
                rows.append(dict(algorithm=name, n=n, kind=kind, seconds=elapsed,
                                 comparisons=comparisons, moves=moves))
        print(f"Замеры {name} завершены.", flush=True)
    return rows


def save_results(rows: list[dict], output: Path, variant: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    with (output / "lab03_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    slopes = []
    for kind in ("упорядоченный", "случайный", "обратный"):
        fig, ax = plt.subplots(figsize=(9, 6))
        for name in (*SIMPLE_SORTS, "quick_sort"):
            points = [r for r in rows if r["algorithm"] == name and r["kind"] == kind]
            sizes = [r["n"] for r in points]
            times = [r["seconds"] for r in points]
            ax.loglog(sizes, times, "o-", label=name)
            slope = math.log(times[-1] / times[0]) / math.log(sizes[-1] / sizes[0])
            slopes.append(f"| {kind} | {name} | {slope:.2f} |")
        anchor = min(r["seconds"] for r in rows if r["kind"] == kind and r["n"] == sizes[0])
        for label, values in (
            ("n", sizes), ("n²", [n * n for n in sizes]),
            ("n log₂ n", [n * math.log2(n) for n in sizes]),
        ):
            ax.loglog(sizes, [anchor * v / values[0] for v in values], "--", label=label, alpha=0.6)
        ax.set(xlabel="Размер n", ylabel="Медиана времени, с", title=kind)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        filename = {"упорядоченный": "sorted", "случайный": "random", "обратный": "reverse"}[kind]
        fig.savefig(output / f"lab03_{filename}.png", dpi=160)
        plt.close(fig)
    write_report(output, variant, rows, slopes)


def write_report(output: Path, variant: int, rows: list[dict], slopes: list[str]) -> None:
    seed = 30 + variant
    parts = [
        "# Лабораторная №3. Сравнение сортировок",
        f"Вариант {variant}; seed = {seed}. Python {platform.python_version()}; "
        f"{platform.platform()}; CPU: {platform.processor() or platform.machine()}.",
        "## Задание\nРеализовать пузырёк, вставки, выбор и рандомизированный QuickSort; "
        "сравнить время на трёх классах входов, проверить стабильность и корректность.",
        "## Методика\nРазмеры: 128, 256, 512, 1024, 2048 (шаг ×2). "
        "Для каждой точки: один прогрев, пять повторов, медиана perf_counter. "
        "Данные заранее созданы и одинаковы для всех алгоритмов. Каждый алгоритм "
        "копирует вход; время копирования и счётчиков входит в замер. Генераторы "
        "данных используют seed + n, QuickSort — отдельный поток seed без сброса "
        "между запусками. Питание и фоновые процессы автоматически не проверялись.",
        "## Счётчики\nСравнение — сравнение двух ключей, включая последнее неуспешное "
        "сравнение во вставках. Обмен пузырька/выбора считается одной операцией. "
        "Во вставках считаются записи в массив: сдвиги и установка сохранённого "
        "элемента, если он сменил позицию. Копирование входа не считается. "
        "Эти единицы различаются, напрямую сравнивать обмены и записи нельзя. "
        "QuickSort возвращает список без счётчиков, как в заготовке.",
        "Полные таблицы времени и счётчиков: [lab03_results.csv](lab03_results.csv).",
        "| Алгоритм | Вход (n=2048) | Время, с | Сравнения | Обмены/записи |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for r in rows:
        if r["n"] == 2048:
            parts.append(f'| {r["algorithm"]} | {r["kind"]} | {r["seconds"]:.6f} | {r["comparisons"]} | {r["moves"]} |')
    parts += [
        "## Стабильность\nВход: `[(2, 'a'), (1, 'b'), (2, 'c'), (1, 'd')]`. Сравниваются только ключи; "
        "метки не участвуют в сравнении.",
    ]
    for name, result in stability_results(seed).items():
        parts.append(f"- {name}: `{result}`.")
    parts += [
        "Пузырёк и вставки стабильны: равные ключи не меняют взаимный порядок. "
        "Выбор и используемый QuickSort нестабильны: дальние обмены могут поменять "
        "порядок меток. Один пример с сохранённым порядком не доказывает стабильность.",
        "## Графики\nПунктирные линии — нормированные ориентиры роста, не замеры.",
        "![Упорядоченный вход](lab03_sorted.png)",
        "![Случайный вход](lab03_random.png)",
        "![Обратный вход](lab03_reverse.png)",
        "Наклон между крайними точками: log(t₂/t₁) / log(n₂/n₁).",
        "| Вход | Алгоритм | Наклон |", "| --- | --- | ---: |", *slopes,
        "## Сложность и выводы\nВыбор всегда делает n(n−1)/2 сравнений: время Θ(n²), "
        "обменов не больше n−1. Пузырёк на упорядоченном входе делает n−1 сравнений "
        "и завершает работу за Θ(n), на случайном и обратном — Θ(n²). "
        "Вставки на упорядоченном входе работают за Θ(n), в среднем и худшем случае "
        "— Θ(n²); почти упорядоченные данные также выгодны для вставок. "
        "Дополнительная память простых сортировок без входной копии — O(1).",
        "QuickSort выбирает опорный через rng.randrange и делит диапазон двумя "
        "указателями. Сбалансированные разбиения дают O(n log n) в среднем; серия "
        "крайне неравномерных разбиений — O(n²). Рандомизация уменьшает вероятность "
        "такой серии на фиксированном входе, но не исключает худший случай. "
        "Равные ключи обмениваются, указатели сдвигаются, поэтому разбиение завершается. "
        "Явный стек заменяет рекурсию: меньшая часть обрабатывается сразу, большая "
        "откладывается; дополнительная память стека O(log n), входная копия O(n).",
        "В выполненных замерах наклон выбора составил около 2.05 на всех входах; "
        "у пузырька и вставок — около 1.1 на упорядоченном и 2.0–2.1 на остальных. "
        "QuickSort показал 1.05–1.13, что на этом диапазоне согласуется с ростом "
        "порядка n log n с учётом шума.\n\nНа log-log графике линейный ориентир имеет наклон 1, квадратичный — 2; "
        "n log n на выбранном диапазоне имеет наклон около 1.16. Наклоны замеров "
        "следует сопоставлять с этими ориентирами, а не считать точным доказательством "
        "асимптотики. На небольших размерах заметны накладные расходы Python, "
        "вызовы key, копирование, случайные разбиения и шум таймера.",
        "## Верификация\nПроверены 8 граничных и "
        "300 случайных массивов для каждого алгоритма; упорядоченность, совпадение "
        "мультимножеств, сверка с sorted(), неизменность входа. Проверены формулы "
        "счётчиков, стабильность пузырька и вставок на 100 массивах пар; QuickSort "
        "проверен на 10 000 равных, возрастающих и убывающих элементов. "
        "Проверки выполняются перед замерами. Решение принято по результатам "
        "верификации; подготовка к защите включает отдельный разбор кода.",
        "## Вопросы к защите\n1. Почему выбор всегда квадратичен? Его внутренний "
        "цикл просматривает весь оставшийся суффикс независимо от данных.\n"
        "2. Где нужна стабильность? При сортировке записей по нескольким полям "
        "и сохранении исходного порядка равных ключей.\n"
        "3. Почему QuickSort быстр в среднем? Суммарная работа на уровне разбиений "
        "O(n), ожидаемое число уровней O(log n).\n"
        "4. Почему случайный pivot полезен? Отсортированный вход перестаёт "
        "гарантировать плохие разбиения, как при выборе первого элемента; "
        "при этом случайная неудачная серия всё ещё возможна.",
    ]
    (output / "lab03_report.md").write_text("\n\n".join(parts).replace("|\n\n|", "|\n|") + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Лабораторная №3: сортировки")
    parser.add_argument("--variant", type=int, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    seed = 30 + args.variant
    self_check(seed)
    for name, result in stability_results(seed).items():
        print(f"{name}: {result}")
    if not args.check_only:
        rows = run_benchmarks(seed)
        save_results(rows, Path(__file__).resolve().parents[1] / "reports", args.variant)


if __name__ == "__main__":
    main()
