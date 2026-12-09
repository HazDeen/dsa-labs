from __future__ import annotations

import argparse
import math
import random
import statistics
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple


SIZES = (1_000, 3_000, 10_000, 30_000, 100_000)
REPEATS = 5
QUERIES = 1_000
PLOT_PATH = Path(__file__).resolve().parents[1] / "reports" / "lab05_search.png"


class Node:
    __slots__ = ("key", "left", "right")

    def __init__(self, key: int) -> None:
        self.key = key
        self.left: Node | None = None
        self.right: Node | None = None


class BST:
    def __init__(self) -> None:
        self.root: Node | None = None
        self._size = 0

    def _find(self, key: int) -> tuple[Node | None, Node | None]:
        parent = None
        node = self.root
        while node is not None and node.key != key:
            parent = node
            node = node.left if key < node.key else node.right
        return parent, node

    def insert(self, key: int) -> None:
        parent, node = self._find(key)
        if node is not None:
            return

        new_node = Node(key)
        if parent is None:
            self.root = new_node
        elif key < parent.key:
            parent.left = new_node
        else:
            parent.right = new_node
        self._size += 1

    def search(self, key: int) -> bool:
        _, node = self._find(key)
        return node is not None

    def delete(self, key: int) -> None:
        parent, node = self._find(key)
        if node is None:
            return

        if node.left is not None and node.right is not None:
            successor_parent = node
            successor = node.right
            while successor.left is not None:
                successor_parent = successor
                successor = successor.left
            node.key = successor.key
            parent, node = successor_parent, successor

        replacement = node.left if node.left is not None else node.right
        if parent is None:
            self.root = replacement
        elif node is parent.left:
            parent.left = replacement
        else:
            parent.right = replacement
        self._size -= 1

    def in_order(self) -> list[int]:
        keys = []

        def visit(node: Node | None) -> None:
            if node is None:
                return
            visit(node.left)
            keys.append(node.key)
            visit(node.right)

        visit(self.root)
        return keys

    def pre_order(self) -> list[int]: #parent -> left -> right
        keys = []

        def visit(node: Node | None) -> None:
            if node is None:
                return
            keys.append(node.key)
            visit(node.left)
            visit(node.right)

        visit(self.root)
        return keys

    def post_order(self) -> list[int]: #left -> right -> parent
        keys = []

        def visit(node: Node | None) -> None:
            if node is None:
                return
            visit(node.left)
            visit(node.right)
            keys.append(node.key)

        visit(self.root)
        return keys

    def level_order(self) -> list[int]:
        if self.root is None:
            return []

        keys = []
        queue = deque([self.root])
        while queue:
            node = queue.popleft()
            keys.append(node.key)
            if node.left is not None:
                queue.append(node.left)
            if node.right is not None:
                queue.append(node.right)
        return keys

    def height(self) -> int:
        if self.root is None:
            return -1

        maximum = 0
        stack = [(self.root, 0)]
        while stack:
            node, depth = stack.pop()
            maximum = max(maximum, depth)
            if node.left is not None:
                stack.append((node.left, depth + 1))
            if node.right is not None:
                stack.append((node.right, depth + 1))
        return maximum

    def size(self) -> int:
        return self._size


class Measurement(NamedTuple):
    n: int
    height: int
    hits: int
    bst_time: float
    list_time: float


def self_check(seed: int) -> None:
    tree = BST()
    tree.delete(1)
    assert not tree.search(1)
    assert tree.height() == -1 and tree.size() == 0
    assert tree.in_order() == tree.pre_order() == tree.post_order() == []
    assert tree.level_order() == []

    for key in (4, 2, 6, 1, 3, 5, 7, 4):
        tree.insert(key)
    assert tree.in_order() == [1, 2, 3, 4, 5, 6, 7]
    assert tree.pre_order() == [4, 2, 1, 3, 6, 5, 7]
    assert tree.post_order() == [1, 3, 2, 5, 7, 6, 4]
    assert tree.level_order() == [4, 2, 6, 1, 3, 5, 7]
    assert tree.height() == 2 and tree.size() == 7

    tree.delete(1)
    assert tree.in_order() == [2, 3, 4, 5, 6, 7]
    tree.delete(2)
    assert tree.in_order() == [3, 4, 5, 6, 7]
    tree.delete(4)
    assert tree.level_order() == [5, 3, 6, 7]
    tree.delete(5)
    assert tree.level_order() == [6, 3, 7]
    assert tree.size() == 3 and not tree.search(5)

    tree = BST()
    for key in (10, 5, 20, 14, 16):
        tree.insert(key)
    tree.delete(10)
    assert tree.level_order() == [14, 5, 20, 16]
    assert tree.in_order() == [5, 14, 16, 20]
    assert tree.size() == 4 and not tree.search(10)

    for keys in ([1, 2], [2, 1]):
        tree = BST()
        for key in keys:
            tree.insert(key)
        tree.delete(keys[0])
        assert tree.in_order() == [keys[1]] and tree.search(keys[1])
        assert tree.height() == 0 and tree.size() == 1
        tree.delete(keys[1])
        assert tree.height() == -1 and tree.size() == 0

    for keys in (range(2_000), range(1_999, -1, -1)):
        tree = BST()
        for key in keys:
            tree.insert(key)
        assert tree.height() == len(keys) - 1
        assert tree.level_order() == list(keys)
        assert tree.search(keys[-1])
        tree.delete(keys[-1])
        assert tree.size() == len(keys) - 1 and not tree.search(keys[-1])

    rng = random.Random(seed)
    for _ in range(300):
        tree = BST()
        expected = set()
        for _ in range(80):
            key = rng.randint(-30, 30)
            action = rng.randrange(3)
            if action == 0:
                tree.insert(key)
                expected.add(key)
            elif action == 1:
                tree.delete(key)
                expected.discard(key)
            else:
                assert tree.search(key) == (key in expected)
            assert tree.in_order() == sorted(expected)
            assert tree.size() == len(expected)
        for key in range(-31, 32):
            assert tree.search(key) == (key in expected)
    print("Проверки пройдены, включая 300 серий по 80 случайных команд.")


def bench(run: Callable[[], int]) -> float:
    run()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def run_benchmarks(seed: int) -> list[Measurement]:
    rng = random.Random(seed)
    results = []
    print(
        f"{'n':>8} {'h':>5} {'успехов':>8} {'BST, мс':>10} {'список, мс':>12}"
    )
    for n in SIZES:
        keys = rng.sample(range(10 * n), n)
        queries = [rng.randint(0, 10 * n) for _ in range(QUERIES)]
        tree = BST()
        for key in keys:
            tree.insert(key)

        def search_bst() -> int:
            hits = 0
            for query in queries:
                hits += tree.search(query)
            return hits

        def search_list() -> int:
            hits = 0
            for query in queries:
                hits += query in keys
            return hits

        height = tree.height()
        expected = set(keys)
        assert tree.in_order() == sorted(expected)
        assert all(tree.search(query) == (query in expected) for query in queries)
        hits = sum(query in expected for query in queries)
        bst_time = bench(search_bst)
        list_time = bench(search_list)
        results.append(Measurement(n, height, hits, bst_time, list_time))
        print(
            f"{n:>8} {height:>5} {hits:>8} "
            f"{bst_time * 1000:>10.3f} {list_time * 1000:>12.3f}",
            flush=True,
        )
    return results


def save_plot(results: list[Measurement], variant: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = [row.n for row in results]
    bst_times = [row.bst_time * 1000 for row in results]
    list_times = [row.list_time * 1000 for row in results]
    figure, (list_axis, bst_axis) = plt.subplots(
        1, 2, figsize=(10, 4.6), layout="constrained"
    )
    figure.suptitle(f"Время 1000 поисков · вариант {variant}")
    list_axis.loglog(sizes, list_times, "o-", color="#a24229", label="Замеры")
    linear_reference = [list_times[0] * n / sizes[0] for n in sizes]
    list_axis.loglog(sizes, linear_reference, "--", color="#555555", label="Ориентир n")
    list_axis.set(title="Список", xlabel="Число ключей n", ylabel="Медиана, мс")
    list_axis.legend()
    bst_axis.plot([math.log2(n) for n in sizes], bst_times, "o-", color="#205b89")
    bst_axis.set(title="BST", xlabel="log₂(n)", ylabel="Медиана, мс")
    bst_axis.set_ylim(bottom=0)
    for axis in (list_axis, bst_axis):
        axis.grid(True, alpha=0.25)
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(PLOT_PATH, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="ЛР №5. Бинарное дерево поиска")
    parser.add_argument("--variant", type=int, required=True, help="номер варианта")
    parser.add_argument("--check-only", action="store_true", help="только проверки")
    args = parser.parse_args()
    seed = 30 + args.variant
    self_check(seed)
    if not args.check_only:
        save_plot(run_benchmarks(seed), args.variant)


if __name__ == "__main__":
    main()
