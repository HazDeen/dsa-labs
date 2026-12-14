from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[1]
P = 31
ALPHAS = (0.1, 0.25, 0.5, 0.75, 1.0, 2.0)
CAPACITY = 4096
N_PROBES = 8192
N_INSERTS = 128
REPEATS = 9
HashFunction = Callable[[str, int], int]
Operation = Callable[[str, int], object]


def poly_hash(key: str, mod: int) -> int:
    result = 0
    for char in key:
        result = (result * P + ord(char)) % mod
    return result


def bad_hash(key: str, mod: int) -> int:
    return (ord(key[0]) if key else 0) % mod


class HashTable:
    INITIAL_CAPACITY = 8

    def __init__(
        self,
        capacity: int = INITIAL_CAPACITY,
        hash_fn: HashFunction = poly_hash,
        max_load_factor: float = 0.75,
    ) -> None:
        if capacity < 1:
            raise ValueError("Число бакетов должно быть положительным")
        if not max_load_factor > 0:
            raise ValueError("Порог загрузки должен быть положительным")
        self._buckets: list[list[tuple[str, object]]] = [
            [] for _ in range(capacity)
        ]
        self._size = 0
        self._hash_fn = hash_fn
        self._max_load_factor = max_load_factor

    def _bucket_index(self, key: str) -> int:
        return self._hash_fn(key, len(self._buckets))

    @property
    def load_factor(self) -> float:
        return len(self) / len(self._buckets)

    def __len__(self) -> int:
        return self._size

    def put(self, key: str, value: object) -> None:
        bucket = self._buckets[self._bucket_index(key)]
        for index, (stored_key, _) in enumerate(bucket):
            if stored_key == key:
                bucket[index] = (key, value)
                return

        if (self._size + 1) / len(self._buckets) > self._max_load_factor:
            self._rehash()
            bucket = self._buckets[self._bucket_index(key)]
        bucket.append((key, value))
        self._size += 1

    def get(self, key: str, default: object = None) -> object:
        for stored_key, value in self._buckets[self._bucket_index(key)]:
            if stored_key == key:
                return value
        return default

    def delete(self, key: str) -> None:
        bucket = self._buckets[self._bucket_index(key)]
        for index, (stored_key, _) in enumerate(bucket):
            if stored_key == key:
                del bucket[index]
                self._size -= 1
                return
        raise KeyError(key)

    def _rehash(self) -> None:
        capacity = 2 * len(self._buckets)
        while (self._size + 1) / capacity > self._max_load_factor:
            capacity *= 2
        buckets: list[list[tuple[str, object]]] = [[] for _ in range(capacity)]
        for bucket in self._buckets:
            for entry in bucket:
                buckets[self._hash_fn(entry[0], capacity)].append(entry)
        self._buckets = buckets

    def chain_lengths(self) -> list[int]:
        return [len(bucket) for bucket in self._buckets]


def check_invariants(table: HashTable) -> None:
    seen = set()
    for index, bucket in enumerate(table._buckets):
        for key, _ in bucket:
            assert table._bucket_index(key) == index, (key, index)
            assert key not in seen, key
            seen.add(key)
    assert sum(table.chain_lengths()) == len(table)
    assert table.load_factor <= table._max_load_factor


def check_random_operations(seed: int) -> None:
    rng = random.Random(seed)
    missing = object()
    for size in (7, 80, 400):
        keys = [f"user_{i:04d}" for i in rng.sample(range(10_000), size)]
        operations = [
            (rng.choice(keys), rng.random(), rng.randrange(1000))
            for _ in range(2_000)
        ]
        for hash_fn in (poly_hash, bad_hash):
            table = HashTable(hash_fn=hash_fn)
            reference = {}
            for step, (key, op, value) in enumerate(operations, 1):
                if op < 0.5:
                    table.put(key, value)
                    reference[key] = value
                elif op < 0.8:
                    assert table.get(key, missing) == reference.get(key, missing)
                else:
                    expected = reference.pop(key, missing)
                    try:
                        table.delete(key)
                    except KeyError as error:
                        assert expected is missing and error.args == (key,)
                    else:
                        assert expected is not missing
                assert len(table) == len(reference)
                if step % 100 == 0:
                    check_invariants(table)
                    for probe in keys:
                        assert table.get(probe, missing) == reference.get(
                            probe, missing
                        )


def self_check(seed: int) -> None:
    assert poly_hash("", 13) == 0
    expected_hash = (ord("я") * P**2 + ord("a") * P + ord("🙂")) % 13
    assert poly_hash("яa🙂", 13) == expected_hash

    table = HashTable()
    missing = object()
    check_invariants(table)
    assert table.get("нет") is None
    assert table.get("нет", missing) is missing
    keys = ("", "a", "я", "🙂", "z" * 1024, "x", "y")
    for key in keys[:6]:
        table.put(key, None)
    assert table.load_factor == 0.75 and len(table.chain_lengths()) == 8
    assert table.get("", missing) is None
    table.put("", 7)
    assert len(table) == 6 and len(table.chain_lengths()) == 8
    table.put(keys[-1], 9)
    assert len(table) == 7 and len(table.chain_lengths()) == 16
    values = [table.get(key, missing) for key in keys]
    assert values == [7, None, None, None, None, None, 9]
    check_invariants(table)

    table = HashTable(capacity=1, hash_fn=bad_hash)
    for key in ("a1", "a2", "a3", "a4"):
        table.put(key, key)
    assert max(table.chain_lengths()) == 4
    for key in ("a2", "a1", "a4", "a3"):
        assert table.get(key) == key
        table.delete(key)
        assert table.get(key, missing) is missing
        check_invariants(table)
    try:
        table.delete("a1")
    except KeyError as error:
        assert error.args == ("a1",)
    else:
        raise AssertionError("Удаление отсутствующего ключа должно дать KeyError")

    check_random_operations(seed)
    print("Самопроверка пройдена: 12 000 случайных операций и граничные случаи.")


def load_keys(directory: Path, variant: int, seed: int) -> list[str]:
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Некорректный паспорт данных в {manifest_path}")
    if manifest.get("variant") != variant or manifest.get("seed") != seed:
        raise ValueError(f"Данные в {directory} не соответствуют варианту {variant}")
    if "pairs" not in manifest.get("sets", []):
        raise ValueError("В паспорте данных отсутствует набор pairs")
    path = directory / "pairs_keys.txt"
    return sorted(set(path.read_text(encoding="utf-8").splitlines()))


def build_table(keys: list[str], capacity: int, hash_fn: HashFunction) -> HashTable:
    table = HashTable(capacity, hash_fn, max_load_factor=float("inf"))
    for key in keys:
        table.put(key, 1)
    return table


def save_histograms(keys: list[str], rng: random.Random, out: Path) -> None:
    from matplotlib import pyplot as plt

    keys = rng.sample(keys, 2_000)
    capacity = 512
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, hash_fn, title, color in zip(
        axes,
        (poly_hash, bad_hash),
        ("Полиномиальный хеш", "Хеш по первому символу"),
        ("tab:blue", "tab:orange"),
    ):
        table = build_table(keys, capacity, hash_fn)
        check_invariants(table)
        counts = dict(sorted(Counter(table.chain_lengths()).items()))
        bars = ax.bar(list(map(str, counts)), counts.values(), color=color)
        ax.bar_label(bars, padding=3, fontsize=9)
        ax.set(title=title, xlabel="Длина цепочки", yscale="log", ylim=(0.7, 1000))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        print(f"{hash_fn.__name__}: {counts}")
    axes[0].set_ylabel("Количество бакетов")
    fig.suptitle("Распределение 2000 ключей по 512 бакетам")
    fig.savefig(out / "lab08_chains.png", dpi=150)
    plt.close(fig)


class Measurement(NamedTuple):
    alpha: float
    n: int
    operation: str
    structure: str
    time_us: float


def bench(prepare: Callable[[], Operation], keys: list[str]) -> float:
    times = []
    for repeat in range(REPEATS + 1):
        operation = prepare()
        start = perf_counter()
        for key in keys:
            operation(key, 0)
        elapsed = perf_counter() - start
        if repeat > 0:
            times.append(elapsed)
    return median(times) * 1_000_000 / len(keys)


def run_benchmarks(keys: list[str], rng: random.Random) -> list[Measurement]:
    results = []
    for target in ALPHAS:
        n = round(target * CAPACITY)
        chosen = rng.sample(keys, n + N_INSERTS)
        present, absent = chosen[:n], chosen[n:]
        hits = rng.choices(present, k=N_PROBES)
        misses = rng.choices(absent, k=N_PROBES)
        table = build_table(present, CAPACITY, poly_hash)
        reference = dict.fromkeys(present, 1)

        def table_put() -> Operation:
            return build_table(present, CAPACITY, poly_hash).put

        def dict_put() -> Operation:
            return reference.copy().__setitem__

        alpha = n / CAPACITY
        for name, probes, prepare_table, prepare_dict in (
            ("get_hit", hits, lambda: table.get, lambda: reference.get),
            ("get_miss", misses, lambda: table.get, lambda: reference.get),
            ("put_new", absent, table_put, dict_put),
        ):
            implementations = (("HashTable", prepare_table), ("dict", prepare_dict))
            for structure, prepare in implementations:
                elapsed = bench(prepare, probes)
                results.append(Measurement(alpha, n, name, structure, elapsed))
                print(f"α={alpha:5.3f} {name:8} {structure:9} {elapsed:8.3f} мкс")
    return results


def save_results(results: list[Measurement], out: Path) -> None:
    from matplotlib import pyplot as plt

    with (out / "lab08_results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(Measurement._fields)
        writer.writerows(results)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    titles = (
        ("get_hit", "Успешный get"),
        ("get_miss", "Неуспешный get"),
        ("put_new", "Вставка нового ключа"),
    )
    for ax, (operation, title) in zip(axes, titles):
        for structure, style in (("HashTable", "o-"), ("dict", "s--")):
            points = [
                row for row in results
                if row.operation == operation and row.structure == structure
            ]
            ax.plot(
                [row.alpha for row in points],
                [row.time_us for row in points],
                style,
                label=structure,
            )
        ax.set(
            title=title, xlabel="Начальная загрузка α", xscale="log", yscale="log"
        )
        ax.set_xticks(ALPHAS, labels=[f"{alpha:g}" for alpha in ALPHAS])
        ax.tick_params(axis="x", which="minor", labelbottom=False)
        ax.grid(alpha=0.25, which="both")
    axes[0].set_ylabel("Время операции, мкс")
    axes[0].legend()
    fig.savefig(out / "lab08_time.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="ЛР 8. Хеш-таблица с цепочками.")
    parser.add_argument("--variant", type=int, default=12, help="номер варианта")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "generated")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    parser.add_argument(
        "--check-only", action="store_true", help="только самопроверка"
    )
    args = parser.parse_args()
    seed = 30 + args.variant
    print(f"Вариант {args.variant}, seed = {seed}.")
    self_check(seed)
    if args.check_only:
        return

    try:
        keys = load_keys(args.data, args.variant, seed)
    except (OSError, ValueError) as error:
        parser.error(
            f"{error}. Создайте данные командой python scripts/generate_data.py "
            f"--variant {args.variant} --only pairs --out {str(args.data)!r}"
        )
    if len(keys) < round(max(ALPHAS) * CAPACITY) + N_INSERTS:
        parser.error("Для эксперимента недостаточно уникальных ключей")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    save_histograms(keys, rng, args.out)
    save_results(run_benchmarks(keys, rng), args.out)
    print(f"Замеры и графики сохранены в {args.out}")


if __name__ == "__main__":
    main()
