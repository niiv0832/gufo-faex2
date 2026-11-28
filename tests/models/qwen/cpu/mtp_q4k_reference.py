"""CPU-эталон компактной головы W1.5а. Вход — байты строк Q8_0 и ID токенов."""

import ctypes
from dataclasses import dataclass
import math
from operator import mul
import struct
from typing import Sequence


# (Число весов, число байтов) одного блока GGML.
BLOCK = {"Q8_0": (32, 34), "Q4_K": (256, 144)}


def row_width(fmt, row):
    values, size = BLOCK[fmt]
    if not row or len(row) % size:
        raise ValueError(f"Неполная строка {fmt}")
    return len(row) // size * values


class GgmlReference:
    """Скалярные CPU-функции libggml-base. Собственного кода Gufo здесь нет."""

    def __init__(self, library):
        self.lib = ctypes.CDLL(str(library))
        f32p = ctypes.POINTER(ctypes.c_float)
        for func in (self.lib.dequantize_row_q8_0, self.lib.dequantize_row_q4_K):
            func.argtypes = (ctypes.c_void_p, f32p, ctypes.c_int64)
            func.restype = None
        self.lib.quantize_row_q4_K_ref.argtypes = (f32p, ctypes.c_void_p, ctypes.c_int64)
        self.lib.quantize_row_q4_K_ref.restype = None

    def unpack(self, fmt, row):
        width = row_width(fmt, row)
        out = (ctypes.c_float * width)()
        decoder = self.lib.dequantize_row_q4_K if fmt == "Q4_K" else self.lib.dequantize_row_q8_0
        decoder(row, out, width)
        return out

    def pack(self, row):
        width = row_width("Q8_0", row)
        if width % 256:
            raise ValueError("Ширина строки Q4_K должна быть кратна 256")
        values = self.unpack("Q8_0", row)
        if not all(map(math.isfinite, values)):
            raise ValueError("Неконечный вес Q8_0")
        out = ctypes.create_string_buffer(width // 256 * 144)
        self.lib.quantize_row_q4_K_ref(values, out, width)
        return out.raw


def decode_blocks(fmt, row):
    """Независимое чтение байтов GGML в порядке столбцов для пакетной проекции."""
    row_width(fmt, row)
    if fmt == "Q8_0":
        for scale, *codes in struct.iter_unpack("<e32b", row):
            for code in codes:
                yield scale * code
        return

    for d, dmin, scales, quants in struct.iter_unpack("<ee12s128s", row):
        for group in range(8):
            if group < 4:
                scale = scales[group] & 63
                offset = scales[group + 4] & 63
            else:
                scale = (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4)
                offset = (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4)
            first = (group // 2) * 32
            for byte in quants[first:first + 32]:
                code = byte >> 4 if group % 2 else byte & 15
                yield d * scale * code - dmin * offset


@dataclass(frozen=True)
class Request:
    history: Sequence[int]
    hidden: Sequence[float]
    temperature: float


@dataclass(frozen=True)
class Score:
    logits: tuple  # Все строки выбранной головы в порядке GGUF / compact IDs.
    ids: tuple     # Победитель greedy или top-32 в пространстве полного словаря.
    q: tuple       # Вероятности sampled-предложения в порядке ids.


def distribution(ids, logits, temperature):
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Недопустимая температура")
    top = sorted(range(len(ids)), key=lambda i: (-logits[i], ids[i]))[:32]
    if temperature == 0:
        return Score(tuple(logits), (ids[top[0]],), ())
    weights = [math.exp((logits[i] - logits[top[0]]) / temperature) for i in top]
    total = math.fsum(weights)
    return Score(tuple(logits), tuple(ids[i] for i in top), tuple(w / total for w in weights))


class DraftHead:
    def __init__(self, ggml, full, ids):
        self.ggml = ggml
        self.full = tuple(full)
        if not self.full:
            raise ValueError("Пустая выходная голова")
        self.width = row_width("Q8_0", self.full[0])
        if any(len(row) != len(self.full[0]) for row in self.full):
            raise ValueError("Разная ширина строк")
        self.ids = tuple(ids)
        self.listed = frozenset(self.ids)
        if self.ids != tuple(sorted(self.listed)) or any(i < 0 or i >= len(self.full) for i in self.ids):
            raise ValueError("Нужны уникальные возрастающие ID исходного словаря")
        self.compact = ()
        if len(self.ids) < len(self.full):
            self.compact = tuple(ggml.pack(self.full[i]) for i in self.ids)

    def _is_compact(self, request):
        if len(request.hidden) != self.width or not all(map(math.isfinite, request.hidden)):
            raise ValueError("Некорректный hidden-вектор")
        return bool(self.compact) and all(i in self.listed for i in request.history[-64:])

    def _weights(self, compact):
        if compact:
            return "Q4_K", self.compact, self.ids
        return "Q8_0", self.full, range(len(self.full))

    def single(self, request):
        fmt, rows, ids = self._weights(self._is_compact(request))
        logits = [math.fsum(map(mul, self.ggml.unpack(fmt, row), request.hidden)) for row in rows]
        return distribution(ids, logits, request.temperature)

    def batch(self, requests):
        """Общая для группы матрица, отдельные hidden, temperature и результат каждой сессии."""
        groups = {}
        for i, request in enumerate(requests):
            groups.setdefault(self._is_compact(request), []).append(i)
        results = [None] * len(requests)
        for compact, members in groups.items():
            fmt, rows, ids = self._weights(compact)
            logits = {i: [] for i in members}
            for row in rows:
                weights = tuple(decode_blocks(fmt, row))
                for i in members:
                    logits[i].append(math.fsum(map(mul, weights, requests[i].hidden)))
            for i in members:
                results[i] = distribution(ids, logits[i], requests[i].temperature)
        return results
