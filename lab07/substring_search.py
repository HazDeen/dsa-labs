from __future__ import annotations

import argparse
import csv
import random
from collections.abc import Callable, Iterator
from dataclasses import astuple, dataclass, fields
from itertools import product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    if not pattern:
        return [], 0

    occurrences = []
    comparisons = 0
    for start in range(len(text) - len(pattern) + 1):
        for offset, char in enumerate(pattern):
            comparisons += 1
            if text[start + offset] != char:
                break
        else:
            occurrences.append(start)
    return occurrences, comparisons


def _prefix_function(pattern: str) -> tuple[list[int], int]:
    prefix = [0] * len(pattern)
    comparisons = 0
    for index in range(1, len(pattern)):
        matched = prefix[index - 1]
        while True:
            comparisons += 1
            if pattern[index] == pattern[matched]:
                prefix[index] = matched + 1
                break
            if matched == 0:
                break
            matched = prefix[matched - 1]
    return prefix, comparisons


def prefix_function(pattern: str) -> list[int]:
    return _prefix_function(pattern)[0]


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    size = len(pattern)
    if size == 0 or size > len(text):
        return [], 0

    prefix, comparisons = _prefix_function(pattern)
    occurrences = []
    matched = 0
    for index, char in enumerate(text):
        while True:
            comparisons += 1
            if char == pattern[matched]:
                matched += 1
                break
            if matched == 0:
                break
            matched = prefix[matched - 1]
        if matched == size:
            occurrences.append(index - size + 1)
            matched = prefix[matched - 1]
    return occurrences, comparisons


def rabin_karp_search(
    text: str, pattern: str, base: int = 256, mod: int = 1_000_000_007
) -> tuple[list[int], int]:
    size = len(pattern)
    last_start = len(text) - size
    if size == 0 or last_start < 0:
        return [], 0

    leading_weight = pow(base, size - 1, mod)
    pattern_hash = 0
    window_hash = 0
    for index, char in enumerate(pattern):
        pattern_hash = (pattern_hash * base + ord(char)) % mod
        window_hash = (window_hash * base + ord(text[index])) % mod

    occurrences = []
    comparisons = 0
    for start in range(last_start + 1):
        if pattern_hash == window_hash:
            for offset, char in enumerate(pattern):
                comparisons += 1
                if text[start + offset] != char:
                    break
            else:
                occurrences.append(start)
        if start < last_start:
            outgoing = ord(text[start]) * leading_weight
            incoming = ord(text[start + size])
            window_hash = ((window_hash - outgoing) * base + incoming) % mod
    return occurrences, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    return {char: index for index, char in enumerate(pattern)}


def good_suffix_table(pattern: str) -> tuple[list[int], int]:
    size = len(pattern)
    shifts = [0] * (size + 1)
    borders = [0] * (size + 1)
    comparisons = 0
    start = size
    border = size + 1
    borders[start] = border

    while start > 0:
        while border <= size:
            comparisons += 1
            if pattern[start - 1] == pattern[border - 1]:
                break
            if shifts[border] == 0:
                shifts[border] = border - start
            border = borders[border]
        start -= 1
        border -= 1
        borders[start] = border

    border = borders[0]
    for start in range(size + 1):
        if shifts[start] == 0:
            shifts[start] = border
        if start == border:
            border = borders[border]
    return shifts, comparisons


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    size = len(pattern)
    last_start = len(text) - size
    if size == 0 or last_start < 0:
        return [], 0

    last = bad_char_table(pattern)
    shifts, comparisons = good_suffix_table(pattern)
    occurrences = []
    start = 0
    while start <= last_start:
        index = size - 1
        while index >= 0:
            comparisons += 1
            char = text[start + index]
            if char != pattern[index]:
                bad_char_shift = index - last.get(char, -1)
                start += max(1, bad_char_shift, shifts[index + 1])
                break
            index -= 1
        else:
            occurrences.append(start)
            start += shifts[0]
    return occurrences, comparisons


Search = Callable[[str, str], tuple[list[int], int]]
ALGORITHMS: tuple[tuple[str, Search], ...] = (
    ("naive", naive_search),
    ("kmp", kmp_search),
    ("rabin_karp", rabin_karp_search),
    ("boyer_moore", boyer_moore_search),
)
ALGORITHM_NAMES = {
    "naive": "Наивный",
    "kmp": "КМП",
    "rabin_karp": "Рабин–Карп",
    "boyer_moore": "Бойер–Мур",
}
TEXT_NAMES = {
    "small_alphabet": "Малый алфавит",
    "natural": "Естественно-подобный текст",
}
TEXT_SIZES = (1_000, 3_000, 10_000, 30_000, 100_000)
PATTERN_LENGTHS = (4, 16, 64)
REPEATS = 5
REPORTS = Path(__file__).resolve().parents[1] / "reports"


def reference_occurrences(text: str, pattern: str) -> list[int]:
    if not pattern:
        return []

    occurrences = []
    start = text.find(pattern)
    while start != -1:
        occurrences.append(start)
        start = text.find(pattern, start + 1)
    return occurrences


def check_search(text: str, pattern: str, expected: list[int]) -> None:
    assert naive_search(text, pattern)[0] == expected
    for name, search in ALGORITHMS[1:]:
        occurrences, comparisons = search(text, pattern)
        assert occurrences == expected, (name, text, pattern, occurrences, expected)
        assert comparisons >= 0


def self_check(seed: int) -> None:
    assert prefix_function("") == []
    assert prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0]
    assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]
    assert bad_char_table("я🙂я") == {"я": 2, "🙂": 1}
    assert good_suffix_table("ABCDABD")[0] == [7, 7, 7, 7, 7, 7, 3, 1]
    assert naive_search("ababa", "aba") == ([0, 2], 7)
    assert kmp_search("ababa", "aba") == ([0, 2], 7)
    assert rabin_karp_search("ababa", "aba") == ([0, 2], 6)
    assert boyer_moore_search("ababa", "aba") == ([0, 2], 8)
    assert rabin_karp_search("acaba", "aba", mod=2) == ([2], 5)

    cases = (
        ("", "", []),
        ("", "x", []),
        ("abc", "", []),
        ("a", "a", [0]),
        ("a", "b", []),
        ("aa", "a", [0, 1]),
        ("ab", "abc", []),
        ("abc", "abc", [0]),
        ("aaaaa", "aaa", [0, 1, 2]),
        ("ababababa", "ababa", [0, 2, 4]),
        ("abcdabce", "abce", [4]),
        ("aaaaaa", "aaab", []),
        ("я🙂я🙂я", "я🙂я", [0, 2]),
        ("log event event", " event", [3, 9]),
    )
    for text, pattern, expected in cases:
        assert reference_occurrences(text, pattern) == expected
        check_search(text, pattern, expected)

    patterns = [
        "".join(chars) for size in range(6) for chars in product("ab", repeat=size)
    ]
    for size in range(9):
        for chars in product("ab", repeat=size):
            text = "".join(chars)
            for pattern in patterns:
                check_search(text, pattern, reference_occurrences(text, pattern))

    rng = random.Random(seed)
    for alphabet in ("ab", "abcdefg", "аб🙂🙂 "):
        for _ in range(200):
            text = "".join(rng.choices(alphabet, k=rng.randrange(1, 301)))
            start = rng.randrange(len(text))
            length = rng.randrange(1, 33)
            present = text[start:start + length]
            arbitrary = "".join(rng.choices(alphabet, k=length))
            for pattern in (present, arbitrary):
                check_search(text, pattern, reference_occurrences(text, pattern))


@dataclass(frozen=True)
class Measurement:
    variant: int
    seed: int
    text_type: str
    text_size: int
    pattern_length: int
    pattern: str
    algorithm: str
    occurrences: int
    comparisons: int
    median_ms: float


def benchmark_inputs(seed: int) -> Iterator[tuple[str, str, str]]:
    from scripts.generate_data import generate_texts

    with TemporaryDirectory() as directory:
        generate_texts(Path(directory), seed, length=TEXT_SIZES[-1] + 1)
        texts = {
            kind: (Path(directory) / f"texts_{kind}.txt").read_text(encoding="utf-8")
            for kind in TEXT_NAMES
        }

    rng = random.Random(seed)
    for kind, source in texts.items():
        for length in PATTERN_LENGTHS:
            start = rng.randrange(TEXT_SIZES[0] - length + 1)
            pattern = source[start:start + length]
            for size in TEXT_SIZES:
                yield kind, source[:size], pattern


def benchmark(variant: int, seed: int) -> list[Measurement]:
    results = []
    for kind, text, pattern in benchmark_inputs(seed):
        expected = reference_occurrences(text, pattern)
        if not expected:
            raise RuntimeError(f"Шаблон {pattern!r} отсутствует в тексте {kind}")
        for name, search in ALGORITHMS:
            occurrences, comparisons = search(text, pattern)
            if occurrences != expected:
                raise RuntimeError(f"{name}: ошибка поиска {pattern!r} в тексте {kind}")
            times = []
            for _ in range(REPEATS):
                start = perf_counter()
                search(text, pattern)
                times.append(perf_counter() - start)
            results.append(
                Measurement(
                    variant,
                    seed,
                    kind,
                    len(text),
                    len(pattern),
                    pattern,
                    name,
                    len(occurrences),
                    comparisons,
                    round(1_000 * median(times), 6),
                )
            )
    return results


def save_results(results: list[Measurement], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "lab07_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(field.name for field in fields(Measurement))
        writer.writerows(map(astuple, results))

    metrics = (
        ("comparisons", "Сравнения символов", "lab07_comparisons.png"),
        ("median_ms", "Время, мс", "lab07_time.png"),
    )
    for metric, label, filename in metrics:
        figure, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, sharey="row")
        for row, (kind, title) in enumerate(TEXT_NAMES.items()):
            for column, length in enumerate(PATTERN_LENGTHS):
                axis = axes[row, column]
                for name, style in zip(ALGORITHM_NAMES, ("o-", "s--", "^-", "D-")):
                    points = [
                        item
                        for item in results
                        if item.algorithm == name
                        and item.text_type == kind
                        and item.pattern_length == length
                    ]
                    axis.loglog(
                        [item.text_size for item in points],
                        [getattr(item, metric) for item in points],
                        style,
                        markerfacecolor="none",
                        label=ALGORITHM_NAMES[name],
                    )
                axis.set_title(f"{title}, m = {length}", fontsize=9)
                axis.grid(True, alpha=0.3)
                if column == 0:
                    axis.set_ylabel(label)
        figure.supxlabel("Длина текста, символы")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        figure.savefig(out_dir / filename, dpi=150)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение алгоритмов поиска подстрок")
    parser.add_argument("--variant", type=int, required=True, help="номер варианта")
    parser.add_argument("--check-only", action="store_true", help="только самопроверка")
    args = parser.parse_args()
    if args.variant < 1:
        parser.error("номер варианта должен быть положительным")

    seed = 30 + args.variant
    self_check(seed)
    print("Самопроверка пройдена")
    if not args.check_only:
        results = benchmark(args.variant, seed)
        save_results(results, REPORTS)
        print(f"Замеров: {len(results)}. Результаты сохранены в {REPORTS}")


if __name__ == "__main__":
    main()
