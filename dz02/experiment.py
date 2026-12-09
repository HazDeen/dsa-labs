"""ДЗ 2. Высота, глубина и скорость поиска в обычном BST."""

import argparse
import csv
import math
import random
import statistics
import time
from pathlib import Path
from typing import NamedTuple

from lab05.bst import BST, Node

SIZES = (100, 300, 1000, 3000, 10000)
RANDOM_TREES = 7
REPEATS = 5
REPORTS = Path(__file__).resolve().parents[1] / "reports"


class Shape(NamedTuple):
    height: int
    mean_depth: float
    keys: list[int]


class Result(NamedTuple):
    n: int
    random_median_height: float
    random_median_mean_depth: float
    ordered_height: int
    ordered_mean_depth: float
    log2_n: float
    random_search_us: float
    ordered_search_us: float


def build(keys: list[int]) -> BST:
    tree = BST()
    for key in keys:
        tree.insert(key)
    return tree


def measure_shape(root: Node | None) -> Shape:
    """Итеративный in-order. Корень на глубине 0, высота пустого дерева −1."""
    stack = []
    keys = []
    height = -1
    total_depth = 0
    node, depth = root, 0
    while node is not None or stack:
        while node is not None:
            stack.append((node, depth))
            node, depth = node.left, depth + 1
        node, depth = stack.pop()
        keys.append(node.key)
        height = max(height, depth)
        total_depth += depth
        node, depth = node.right, depth + 1
    mean = total_depth / len(keys) if keys else 0.0
    return Shape(height, mean, keys)


def self_check(seed: int) -> None:
    assert measure_shape(None) == (-1, 0.0, [])
    assert measure_shape(build([5]).root) == (0, 0.0, [5])
    assert measure_shape(build([4, 2, 6, 1, 3, 5, 7]).root) == (
        2, 10 / 7, list(range(1, 8))
    )
    for n in (2, 10, 1100):
        keys = list(range(1, n + 1))
        assert measure_shape(build(keys).root) == (n - 1, (n - 1) / 2, keys)
        assert measure_shape(build(keys[::-1]).root) == (n - 1, (n - 1) / 2, keys)
    rng = random.Random(seed)
    for n in range(1, 201):
        keys = rng.sample(range(-n, n + 1), n)
        tree = build(keys)
        shape = measure_shape(tree.root)
        assert shape.keys == tree.in_order() == sorted(keys)
        assert shape.height == tree.height()
        assert 0 <= shape.mean_depth <= shape.height


def time_search(tree: BST, queries: list[int]) -> float:
    def search_series() -> int:
        return sum(tree.search(key) for key in queries)

    assert search_series() == len(queries)
    durations = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        search_series()
        durations.append(time.perf_counter() - start)
    return statistics.median(durations) * 1e6 / len(queries)


def experiment(seed: int) -> list[Result]:
    rng = random.Random(seed)
    query_rng = random.Random(seed)
    results = []
    for n in SIZES:
        keys = list(range(1, n + 1))
        queries = query_rng.choices(keys, k=1000)
        ordered = build(keys)
        ordered_shape = measure_shape(ordered.root)
        assert ordered_shape == (n - 1, (n - 1) / 2, keys)
        heights = []
        depths = []
        random_tree = build(rng.sample(keys, n))
        random_us = time_search(random_tree, queries)
        for i in range(RANDOM_TREES):
            if i:
                random_tree = build(rng.sample(keys, n))
            shape = measure_shape(random_tree.root)
            assert shape.keys == keys
            heights.append(shape.height)
            depths.append(shape.mean_depth)
        result = Result(n, statistics.median(heights), statistics.median(depths),
                        ordered_shape.height, ordered_shape.mean_depth, math.log2(n),
                        random_us, time_search(ordered, queries))
        results.append(result)
        print(f"n={n:5d}  h: {result.random_median_height:2g}/{result.ordered_height:<4d}"
              f"  глубина: {result.random_median_mean_depth:.2f}/"
              f"{result.ordered_mean_depth:.1f}  мкс: "
              f"{result.random_search_us:.2f}/{result.ordered_search_us:.2f}", flush=True)
    return results


def save_plot(results: list[Result], path: Path, variant: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained")
    sizes = [row.n for row in results]
    panels = (
        ("Высота, рёбер", [row.random_median_height for row in results],
         [row.ordered_height for row in results]),
        ("Средняя глубина, рёбер", [row.random_median_mean_depth for row in results],
         [row.ordered_mean_depth for row in results]),
    )
    for axis, (label, random_values, ordered_values) in zip(axes, panels):
        axis.loglog(sizes, sizes, "--", color="#64748b", linewidth=2.8, label="n")
        axis.loglog(sizes, [row.log2_n for row in results], ":", color="#475569",
                   label="log₂(n)")
        axis.loglog(sizes, random_values, "o-", color="#2563eb", label="Случайный")
        axis.loglog(sizes, ordered_values, "s-", color="#b45309", label="Упорядоченный")
        axis.set(xlabel="Число узлов n", ylabel=label)
        axis.grid(True, which="major", alpha=0.25)
    axes[1].legend(loc="upper left", frameon=False)
    fig.suptitle(f"Форма BST при двух порядках вставки · вариант {variant}")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, default=REPORTS)
    args = parser.parse_args()
    seed = 30 + args.variant
    self_check(seed)
    print(f"Вариант {args.variant}, seed={seed}. Самопроверка пройдена.", flush=True)
    results = experiment(seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "dz02_results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(Result._fields)
        writer.writerows(results)
    save_plot(results, args.output_dir / "dz02_bst.png", args.variant)


if __name__ == "__main__":
    main()
