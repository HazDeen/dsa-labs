"""Границы и независимые эталоны для детектора ДЗ 3."""

import random
from collections import Counter

from dz03.detector import (
    Event,
    FrequencyTable,
    Window,
    burst_windows,
    course_patterns,
    event_frequencies,
    find_all,
    find_signatures,
    metrics,
    prefix_function,
)


def test_frequency_matches_counter_and_chain_invariants():
    rng = random.Random(42)
    events = [Event(i, f"process_{rng.randrange(40)}", str(rng.randrange(9)), "")
              for i in range(1500)]
    assert list(event_frequencies([]).items()) == []
    table = event_frequencies(events)
    expected = Counter((e.process, e.event_type) for e in events)
    assert dict(table.items()) == expected
    assert len(table.buckets) > len(FrequencyTable().buckets)
    assert table.size == sum(map(len, table.buckets)) == len(expected)
    assert any(len(chain) > 1 for chain in table.buckets)
    for slot, bucket in enumerate(table.buckets):
        assert all(table._hash(key) % len(table.buckets) == slot for key, _ in bucket)


def reference_windows(events, kind, width, threshold):
    starts = sorted({e.seconds for e in events if e.event_type == kind})
    result = []
    covered = set()
    for start in starts:
        indices = [i for i, e in enumerate(events)
                   if e.event_type == kind and start <= e.seconds < start + width]
        if len(indices) > threshold:
            result.append(Window(kind, start, start + width, len(indices),
                                 indices[0], indices[-1]))
            covered.update(indices)
    return result, covered


def test_window_boundaries_and_equal_timestamps():
    events = [Event(t, "p", kind, "") for t, kind in
              [(0, "x"), (0, "x"), (9, "y"), (10, "x"), (19, "x"), (20, "x")]]
    # Два старта на 0 дают одно окно. Вход на 10 исключён из [0, 10).
    windows, lines = burst_windows(events, "x", 10, 1)
    assert windows == [
        Window("x", 0, 10, 2, 0, 1),
        Window("x", 10, 20, 2, 3, 4),
        Window("x", 19, 29, 2, 4, 5),
    ]
    assert lines == {0, 1, 3, 4, 5}
    assert burst_windows(events, "x", 10, 2) == ([], set())
    assert burst_windows([], "x", 10, 0) == ([], set())


def test_windows_match_naive_on_200_inputs():
    rng = random.Random(42)
    for size in range(200):
        times = sorted(rng.randrange(2 * size + 1) for _ in range(size))
        events = [Event(t, "p", rng.choice(("x", "y")), "") for t in times]
        width, threshold = rng.randint(1, 25), rng.randint(0, 5)
        assert burst_windows(events, "x", width, threshold) == reference_windows(
            events, "x", width, threshold
        )


def reference_positions(text, pattern):
    start = 0
    positions = []
    while (index := text.find(pattern, start)) >= 0:
        positions.append(index)
        start = index + 1
    return positions


def test_kmp_matches_str_find_with_overlaps():
    assert list(find_all("абабаба", "аба", prefix_function("аба"))) == [0, 2, 4]
    assert list(find_all("", "", [])) == [0]
    assert list(find_all("abc", "longer", prefix_function("longer"))) == []
    rng = random.Random(42)
    for _ in range(300):
        text = "".join(rng.choices("abю", k=rng.randrange(120)))
        pattern = "".join(rng.choices("abю", k=rng.randrange(10)))
        expected = reference_positions(text, pattern)
        assert list(find_all(text, pattern, prefix_function(pattern))) == expected


def test_signature_event_type_and_metrics():
    pattern = course_patterns()[0]
    events = [
        Event(0, "p", "other", pattern.text),
        Event(1, "p", pattern.event_type, f"x{pattern.text}"),
    ]
    assert find_signatures(events, [pattern]) == [(1, pattern.name, pattern.step, 1)]
    assert metrics({1, 2, 3}, {2, 3, 4, 5}) == (2, 1, 2, 2 / 3, 1 / 2)
    assert metrics(set(), {2}) == (0, 0, 1, 0.0, 0.0)
    assert metrics({2}, set()) == (0, 1, 0, 0.0, 0.0)
