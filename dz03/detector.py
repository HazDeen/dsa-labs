"""ДЗ 3. Частоты, всплески и сигнатуры в синтетическом журнале ОС."""

import csv
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from scripts.generate_data import BURST_WINDOW_SECONDS, SIGNATURES

EPOCH = datetime(1970, 1, 1)
BURST_TYPES = ("login", "net_conn", "exec")
DEFAULT_THRESHOLD = 25
Key = tuple[str, str]


class Event(NamedTuple):
    seconds: float
    process: str
    event_type: str
    details: str


class Window(NamedTuple):
    event_type: str
    start: float
    stop: float
    count: int
    first_line: int
    last_line: int


class Pattern(NamedTuple):
    name: str
    step: int
    event_type: str
    text: str
    prefix: list[int]


class Match(NamedTuple):
    line: int
    name: str
    step: int
    offset: int


def load_log(path: Path) -> list[Event]:
    events = []
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file, delimiter=";")
        if next(reader, None) != ["timestamp", "process", "event_type", "details"]:
            raise ValueError(f"Неверный заголовок журнала: {path}")
        for timestamp, process, event_type, details in reader:
            seconds = (datetime.fromisoformat(timestamp) - EPOCH).total_seconds()
            if events and events[-1].seconds > seconds:
                raise ValueError(f"Нарушен порядок времени в строке CSV {reader.line_num}")
            events.append(Event(seconds, process, event_type, details))
    return events


class FrequencyTable:
    """Счётчики на хеш-таблице с цепочками и удвоением ёмкости."""

    def __init__(self) -> None:
        self.buckets: list[list[tuple[Key, int]]] = [[] for _ in range(8)]
        self.size = 0

    @staticmethod
    def _hash(key: Key) -> int:
        value = 2166136261
        for part in key:
            # Код 0x110000 отделяет части ключа и лежит вне диапазона Unicode.
            for char in part:
                value = ((value ^ ord(char)) * 16777619) & 0xFFFFFFFF
            value = ((value ^ 0x110000) * 16777619) & 0xFFFFFFFF
        return value

    def _slot(self, key: Key) -> int:
        return self._hash(key) % len(self.buckets)

    def increment(self, key: Key) -> None:
        chain = self.buckets[self._slot(key)]
        for index, (stored_key, count) in enumerate(chain):
            if key == stored_key:
                chain[index] = (key, count + 1)
                return
        chain.append((key, 1))
        self.size += 1
        if self.size * 4 > len(self.buckets) * 3:
            old_buckets = self.buckets
            self.buckets = [[] for _ in range(2 * len(old_buckets))]
            for old_chain in old_buckets:
                for entry in old_chain:
                    self.buckets[self._slot(entry[0])].append(entry)

    def items(self) -> Iterator[tuple[Key, int]]:
        for chain in self.buckets:
            yield from chain


def event_frequencies(events: list[Event]) -> FrequencyTable:
    table = FrequencyTable()
    for event in events:
        table.increment((event.process, event.event_type))
    return table


def burst_windows(
    events: list[Event], event_type: str, width: float, threshold: int
) -> tuple[list[Window], set[int]]:
    """Уникальные по времени окна [start, start + width) и покрытые строки типа."""
    indices = [line for line, event in enumerate(events) if event.event_type == event_type]
    times = [events[line].seconds for line in indices]
    windows = []
    lines = set()
    left = right = covered = 0
    while left < len(times):
        start = times[left]
        stop = start + width
        right = max(right, left)
        while right < len(times) and times[right] < stop:
            right += 1
        if right - left > threshold:
            windows.append(Window(event_type, start, stop, right - left,
                                  indices[left], indices[right - 1]))
            # Добавляем только ещё не покрытый хвост пересекающихся окон.
            for i in range(max(left, covered), right):
                lines.add(indices[i])
            covered = right
        left += 1
        while left < len(times) and times[left] == start:
            left += 1
    return windows, lines


def prefix_function(pattern: str) -> list[int]:
    prefix = [0] * len(pattern)
    for i in range(1, len(pattern)):
        length = prefix[i - 1]
        while length and pattern[i] != pattern[length]:
            length = prefix[length - 1]
        if pattern[i] == pattern[length]:
            length += 1
        prefix[i] = length
    return prefix


def find_all(text: str, pattern: str, prefix: list[int]) -> Iterator[int]:
    """КМП возвращает смещения всех вхождений, включая перекрывающиеся."""
    if not pattern:
        yield from range(len(text) + 1)
        return
    length = 0
    for i, char in enumerate(text):
        while length and char != pattern[length]:
            length = prefix[length - 1]
        if char == pattern[length]:
            length += 1
        if length == len(pattern):
            yield i + 1 - length
            length = prefix[length - 1]


def course_patterns() -> list[Pattern]:
    return [
        Pattern(spec["name"], step, kind, text, prefix_function(text))
        for spec in SIGNATURES
        for step, (kind, text) in enumerate(spec["steps"], start=1)
    ]


def find_signatures(events: list[Event], patterns: list[Pattern]) -> list[Match]:
    matches = []
    for line, event in enumerate(events):
        for pattern in patterns:
            if event.event_type == pattern.event_type:
                for offset in find_all(event.details, pattern.text, pattern.prefix):
                    matches.append(Match(line, pattern.name, pattern.step, offset))
    return matches


class Score(NamedTuple):
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float


def metrics(found: set[int], expected: set[int]) -> Score:
    tp = len(found & expected)
    return Score(tp, len(found) - tp, len(expected) - tp,
                 tp / len(found) if found else 0.0, tp / len(expected) if expected else 0.0)
