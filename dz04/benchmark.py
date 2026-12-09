"""ДЗ 4. Эксперимент на эмбеддингах своего варианта."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from collections.abc import Callable
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import numpy as np

from dz04.semantic_matching import (
    LSHIndex,
    Vectors,
    exact_top_k,
    normalize_rows,
    random_hyperplanes,
    recall_at_k,
)

ROOT = Path(__file__).resolve().parents[1]
BITS = (2, 4, 8, 12, 16)
SCALE_BITS = 4
SCALE_SIZES = (64, 128, 256, 512, 1024)


@dataclass(frozen=True)
class Measurement:
    vacancies: int
    method: str
    m: int | None
    query_us: float
    build_ms: float | None
    recall_at_k: float
    mean_candidates: float
    empty_queries_pct: float
    fewer_than_k_pct: float


def load_vectors(path: Path) -> tuple[list[str], Vectors]:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        header = next(reader, [])
        rows = list(reader)
    if not rows or len(header) < 2 or header[0] != "id":
        raise ValueError(f"Ожидалась таблица id и координат: {path}")
    if any(len(row) != len(header) for row in rows):
        raise ValueError(f"В строках разное число координат: {path}")
    ids = [row[0] for row in rows]
    vectors = np.array([row[1:] for row in rows], dtype=np.float64)
    return ids, normalize_rows(vectors)


def median_seconds(call: Callable[[], object], repeats: int) -> float:
    call()  # прогрев измеряемой операции
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        durations.append(time.perf_counter() - start)
    return statistics.median(durations)


def time_per_query(
    search: Callable[[Vectors], list[int]], queries: Vectors, repeats: int
) -> float:
    def run_series() -> None:
        for query in queries:
            search(query)

    return median_seconds(run_series, repeats) * 1e6 / len(queries)


def measure(
    queries: Vectors,
    vacancies: Vectors,
    planes: Vectors,
    bit_counts: tuple[int, ...],
    k: int,
    repeats: int,
) -> tuple[list[Measurement], list[list[int]]]:
    def search_exact(query: Vectors) -> list[int]:
        return exact_top_k(query, vacancies, k)

    n = len(vacancies)
    exact_answers = [search_exact(query) for query in queries]
    exact_us = time_per_query(search_exact, queries, repeats)
    results = [Measurement(n, "exact", None, exact_us, None, 1.0, n, 0, 100 * (n < k))]

    for m in bit_counts:
        active_planes = planes[:m]

        def build() -> LSHIndex:
            return LSHIndex(vacancies, active_planes)

        build_ms = median_seconds(build, repeats) * 1e3
        index = build()

        def search_lsh(query: Vectors) -> list[int]:
            return index.top_k(query, k)

        query_us = time_per_query(search_lsh, queries, repeats)
        recalls = [recall_at_k(exact, search_lsh(query))
                   for exact, query in zip(exact_answers, queries)]
        candidate_counts = [len(index.candidates(query)) for query in queries]
        results.append(Measurement(
            n, "lsh", m, query_us, build_ms, statistics.fmean(recalls),
            statistics.fmean(candidate_counts),
            100 * sum(count == 0 for count in candidate_counts) / len(queries),
            100 * sum(count < k for count in candidate_counts) / len(queries),
        ))
    return results, exact_answers


def check_ground_truth(
    path: Path, resume_ids: list[str], vacancy_ids: list[str], answers: list[list[int]]
) -> None:
    truth = json.loads(path.read_text(encoding="utf-8"))
    matches = truth["matches"]
    if len(matches) != len(resume_ids):
        raise ValueError("Число резюме в CSV и эталоне не совпадает")
    hits = []
    cluster_sizes = []
    for resume_id, answer in zip(resume_ids, answers):
        relevant = matches[resume_id]
        hits.append(sum(vacancy_ids[i] in relevant for i in answer))
        cluster_sizes.append(len(relevant))

    retrieved = sum(map(len, answers))
    fully_relevant = sum(hit == len(answer) for hit, answer in zip(hits, answers))
    print(f"Эталон: {truth['k']} профессий, "
          f"{min(cluster_sizes)}–{max(cluster_sizes)} вакансий одной профессии.")
    print(f"Точный поиск: {sum(hits)}/{retrieved} вакансий нужной профессии "
          f"({sum(hits) / retrieved:.2%}); все ответы релевантны для "
          f"{fully_relevant}/{len(answers)} резюме.")


def save_csv(path: Path, measurements: list[Measurement]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(field.name for field in fields(Measurement))
        for result in measurements:
            writer.writerow(f"{v:.6f}" if isinstance(v, float) else v
                            for v in astuple(result))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, required=True, help="номер варианта")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "generated")
    parser.add_argument("--k", type=int, default=10, help="размер топа")
    parser.add_argument("--repeats", type=int, default=5, help="повторы после прогрева")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "dz04_results.csv")
    args = parser.parse_args()
    if args.k < 1 or args.repeats < 5:
        parser.error("требуются k >= 1 и не менее пяти повторов")

    try:
        manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
        seed = 30 + args.variant
        if (manifest["variant"] != args.variant or manifest["seed"] != seed
                or "embeddings" not in manifest["sets"]):
            raise ValueError("в паспорте нет эмбеддингов запрошенного варианта")
        resume_ids, queries = load_vectors(args.data / "embeddings_resumes.csv")
        vacancy_ids, vacancies = load_vectors(args.data / "embeddings_vacancies.csv")
        if queries.shape[1] != vacancies.shape[1]:
            raise ValueError("размерности резюме и вакансий различаются")
        truth_path = args.data / "embeddings_ground_truth.json"
        if not truth_path.is_file():
            raise ValueError(f"отсутствует {truth_path}")
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"{error}. Сгенерируйте набор командой: python scripts/"
                     f"generate_data.py --variant {args.variant} --only embeddings")

    print(f"Вариант {args.variant}, seed={seed}, k={args.k}, d={vacancies.shape[1]}, "
          f"запросов {len(queries)}, вакансий {len(vacancies)}, повторов {args.repeats}.")
    planes = random_hyperplanes(max(BITS), vacancies.shape[1], random.Random(seed))
    results, answers = measure(queries, vacancies, planes, BITS, args.k, args.repeats)
    check_ground_truth(truth_path, resume_ids, vacancy_ids, answers)
    print(f"Пример: {resume_ids[0]} → {', '.join(vacancy_ids[i] for i in answers[0])}")

    print(f"{'Поиск':<10} {'мкс/запрос':>11} {'recall':>9} {'кандидатов':>11}")
    for result in results:
        name = "Точный" if result.m is None else f"LSH m={result.m}"
        print(f"{name:<10} {result.query_us:11.2f} {result.recall_at_k:9.4f} "
              f"{result.mean_candidates:11.1f}")

    scaling = []
    for size in SCALE_SIZES:
        if size < len(vacancies):
            points, _ = measure(
                queries, vacancies[:size], planes, (SCALE_BITS,), args.k, args.repeats
            )
            scaling.extend(points)
    save_csv(args.output, scaling + results)
    print(f"Результаты, включая замеры по размерам базы: {args.output}")


if __name__ == "__main__":
    main()
