"""Запуск детектора ДЗ 3, замеры и опциональная сверка с ответами."""

import argparse
import csv
import json
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import timedelta
from pathlib import Path

from dz03.detector import (
    BURST_TYPES,
    BURST_WINDOW_SECONDS,
    DEFAULT_THRESHOLD,
    EPOCH,
    Event,
    burst_windows,
    course_patterns,
    event_frequencies,
    find_signatures,
    load_log,
    metrics,
)

ROOT = Path(__file__).resolve().parents[1]
SIZES = (1000, 3000, 10000, 30000)
REPEATS = 5


def save_csv(path: Path, header: Iterable[str], rows: Iterable[Iterable[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def bench(call: Callable[[], object]) -> float:
    call()
    durations = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        call()
        durations.append(time.perf_counter() - start)
    return statistics.median(durations) * 1000


def save_plot(path: Path, times: list[tuple[int, float, float, float]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(7.6, 4.5), layout="constrained")
    sizes = [row[0] for row in times]
    for column, label, color, style in ((1, "Частоты", "#2563eb", "s-"),
                                        (2, "Окна", "#b45309", "o-"),
                                        (3, "Сигнатуры (КМП)", "#047857", "v--")):
        axis.loglog(sizes, [row[column] for row in times], style, label=label,
                    color=color, markerfacecolor="white" if column == 3 else color)
    axis.loglog(sizes, [times[0][1] * n / sizes[0] for n in sizes],
                ":", color="#64748b", label="Линейный рост")
    axis.set(title="Время этапов детектора", xlabel="Число записей n",
             ylabel="Медиана, мс")
    axis.grid(True, which="major", alpha=0.25)
    axis.legend(frameon=False)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def detect_bursts(events: list[Event], types: tuple[str, ...], threshold: int):
    all_windows = []
    all_lines = set()
    for kind in types:
        windows, lines = burst_windows(events, kind, BURST_WINDOW_SECONDS, threshold)
        all_windows.extend(windows)
        all_lines.update(lines)
    return all_windows, all_lines


def evaluate_answer(path: Path, burst_lines: set[int], signature_lines: set[int]) -> None:
    answer = json.loads(path.read_text(encoding="utf-8"))
    burst_expected = {
        index for burst in answer["bursts"]
        for index in range(burst["start_index"], burst["end_index"] + 1)
    }
    signature_expected = {index for sig in answer["signatures"] for index in sig["indices"]}
    for name, found, expected in (
        ("Всплески", burst_lines, burst_expected),
        ("Сигнатуры", signature_lines, signature_expected),
        ("Все аномалии", burst_lines | signature_lines, burst_expected | signature_expected),
    ):
        score = metrics(found, expected)
        print(f"{name}: TP={score.tp}, FP={score.fp}, FN={score.fn}, "
              f"precision={score.precision:.4f}, recall={score.recall:.4f}")
        if found - expected:
            print(f"  Первые FP: {sorted(found - expected)[:10]}")
        if expected - found:
            print(f"  Первые FN: {sorted(expected - found)[:10]}")


def timestamp(seconds: float) -> str:
    return (EPOCH + timedelta(seconds=seconds)).isoformat()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "generated")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--event-type", action="append", help="тип для окна, можно повторять")
    parser.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD)
    parser.add_argument("--verify", action="store_true", help="сверка с logs_answers.json")
    args = parser.parse_args()
    if args.threshold < 0:
        parser.error("порог должен быть неотрицательным")
    try:
        manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["variant"] != args.variant or manifest["seed"] != 30 + args.variant
                or "logs" not in manifest["sets"]):
            raise ValueError("в паспорте нет журнала запрошенного варианта")
        events = load_log(args.data / "logs_events.csv")
    except (ValueError, KeyError, OSError) as exc:
        parser.error(f"{exc}. Запустите python scripts/generate_data.py "
                     f"--variant {args.variant} --only logs")

    types = tuple(args.event_type) if args.event_type else BURST_TYPES
    print(f"Вариант {args.variant}, seed={30 + args.variant}, записей {len(events)}, "
          f"окно {BURST_WINDOW_SECONDS} с, порог > {args.threshold}, типы {types}.")

    frequencies = event_frequencies(events)
    assert dict(frequencies.items()) == Counter((e.process, e.event_type) for e in events)
    windows, burst_lines = detect_bursts(events, types, args.threshold)
    patterns = course_patterns()
    matches = find_signatures(events, patterns)
    signature_lines = {match.line for match in matches}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.output_dir / "dz03_frequencies.csv", ("process", "event_type", "count"),
             ((proc, event_type, count)
              for (proc, event_type), count in sorted(frequencies.items())))
    save_csv(args.output_dir / "dz03_windows.csv",
             ("event_type", "t_start", "t_stop_exclusive", "count", "first_line", "last_line"),
             ((w.event_type, timestamp(w.start), timestamp(w.stop), w.count,
               w.first_line, w.last_line) for w in sorted(windows, key=lambda w: w.start)))
    save_csv(args.output_dir / "dz03_signatures.csv",
             ("line", "timestamp", "process", "event_type", "name", "step", "offset"),
             ((m.line, timestamp(events[m.line].seconds), events[m.line].process,
               events[m.line].event_type, m.name, m.step, m.offset) for m in matches))
    print(f"Частотных пар {frequencies.size}, окон {len(windows)}, "
          f"строк всплесков {len(burst_lines)}, сигнатурных вхождений {len(matches)}.")

    times = []
    sizes = [size for size in SIZES if size < len(events)] + [len(events)]
    for size in sizes:
        data = events[:size]
        row = (size, bench(lambda: event_frequencies(data)),
               bench(lambda: detect_bursts(data, types, args.threshold)),
               bench(lambda: find_signatures(data, patterns)))
        times.append(row)
        print(f"n={size}: частоты {row[1]:.3f}, окно {row[2]:.3f}, КМП {row[3]:.3f} мс")
    save_csv(args.output_dir / "dz03_results.csv",
             ("n", "frequency_ms", "bursts_ms", "signatures_ms"), times)
    if len(times) > 1:
        save_plot(args.output_dir / "dz03_runtime.png", times)

    if args.verify:
        evaluate_answer(args.data / "logs_answers.json", burst_lines, signature_lines)


if __name__ == "__main__":
    main()
