"""Проверки W1.5а на синтетических весах без модели и устройства HIP."""

import hashlib
import math
import os
import struct
import unittest

from mtp_q4k_reference import DraftHead, GgmlReference, Request, decode_blocks, distribution


WIDTH = 2048


def source_row(seed):
    blocks = []
    for block in range(WIDTH // 32):
        scale = ((block + seed) % 9 - 4) / 256
        codes = [(lane * 7 + block * 19 + seed * 13 + lane * seed) % 255 - 127
                 for lane in range(32)]
        blocks.append(struct.pack("<e32b", scale, *codes))
    return b"".join(blocks)


def hidden(seed):
    return tuple(((i * (7 + seed) + i // 32 + seed) % 61 - 30) / 256
                 for i in range(WIDTH))


class DraftHeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ggml = GgmlReference(os.environ["GGML_REFERENCE_LIBRARY"])
        cls.full = tuple(source_row(i) for i in range(47))
        # 35 строк, включая последний ID. Пропуски имитируют исключённые токены.
        cls.ids = tuple(i for i in range(len(cls.full)) if i % 4 != 1)
        cls.head = DraftHead(cls.ggml, cls.full, cls.ids)

    def test_packed_bytes_and_order(self):
        # Отпечатки получены прямым вызовом ggml на аналитических float-весах.
        golden = {
            0: "0d83fffef12602b14fdd654310fb4dcb1b15102eb39965cc1a1287919dd12317",
            3: "655b079bf87016ff26a69c15e96a6029c3d53136969901619b29e132375facc8",
            11: "eacbf63807d7beee7cc55589bbc6e56617873393bb8521410618719a8e688a5f",
        }
        self.assertEqual(len(self.head.compact), len(self.ids))
        for slot, token in enumerate(self.ids):
            row = self.head.compact[slot]
            self.assertEqual(len(row), 1152)
            self.assertEqual(row, self.ggml.pack(self.full[token]))
            if token in golden:
                self.assertEqual(hashlib.sha256(row).hexdigest(), golden[token])
            for fmt, data in (("Q4_K", row), ("Q8_0", self.full[token])):
                self.assertEqual(tuple(decode_blocks(fmt, data)), tuple(self.ggml.unpack(fmt, data)))
        self.assertEqual(self.full, tuple(source_row(i) for i in range(47)))

    def test_scalar_projection_on_known_coordinates(self):
        for history, ids, fmt, weights in (([2], self.ids, "Q4_K", self.head.compact),
                                            ([1], tuple(range(47)), "Q8_0", self.full)):
            x = [0.0] * WIDTH
            x[0], x[32], x[2047] = 1, -0.5, 2
            result = self.head.single(Request(history, x, 0.7))
            expected = []
            for row in weights:
                w = list(decode_blocks(fmt, row))
                expected.append(w[0] - 0.5 * w[32] + 2 * w[-1])
            self.assertEqual(result.logits, tuple(expected))
            top = sorted(zip(ids, expected), key=lambda item: (-item[1], item[0]))[:32]
            self.assertEqual(result.ids, tuple(token for token, _ in top))
            z = sum(math.exp(v / 0.7) for _, v in top)
            self.assertEqual(len(result.q), len(top))
            for (_, logit), q in zip(top, result.q):
                self.assertAlmostEqual(q, math.exp(logit / 0.7) / z, places=14)

    def test_c4_and_mixed_batches_against_scalar(self):
        compact = [Request([0, 2], hidden(i), (0, 0.5, 0.7, 1)[i]) for i in range(4)]
        whole = [Request([1], r.hidden, r.temperature) for r in compact]
        mixed = [compact[2], whole[1], compact[0], whole[3]]
        eight = [Request([2], hidden(i), 0.7) for i in range(8)]
        for cohort in (compact[:2], compact, whole, mixed, mixed[::-1], compact[:3] + whole[:1],
                       compact + whole, eight):
            batch = self.head.batch(cohort)
            self.assertEqual(batch, [self.head.single(r) for r in cohort])
        small, full = self.head.batch([compact[1], whole[1]])
        self.assertNotEqual(small.logits, tuple(full.logits[i] for i in self.ids))
        self.assertNotEqual(small.q, full.q)

    def test_history_boundary_and_ties(self):
        x = [0.0] * WIDTH
        for history, ids in (([1] + [2] * 63, tuple(range(47))), ([1] + [2] * 64, self.ids),
                             ([], self.ids), ([4000], tuple(range(47)))):
            score = self.head.single(Request(history, x, 1))
            self.assertEqual(len(score.logits), len(ids))
            self.assertEqual(score.ids, ids[:32])
            self.assertEqual(score.q, (1 / 32,) * 32)
        short = distribution((2, 9, 20), (1.0, 2.0, 2.0), 0)
        self.assertEqual((short.ids, short.q), ((9,), ()))
        self.assertEqual(distribution((2, 9), (2.0, 2.0), 1).q, (0.5, 0.5))

    def test_full_head_fallback_and_zero_weights(self):
        zero_row = bytes(2176)
        packed = self.ggml.pack(zero_row)
        self.assertEqual(len(packed), 1152)
        self.assertTrue(all(x == 0 for x in decode_blocks("Q4_K", packed)))
        rows = (zero_row, self.full[2])
        request = Request([0], hidden(3), 1)
        for ids in ((), (0, 1)):
            head = DraftHead(self.ggml, rows, ids)
            self.assertFalse(head.compact)
            result = head.single(request)
            self.assertEqual(len(result.q), 2)
            self.assertEqual(result.logits[0], 0)
            self.assertEqual(head.batch([request, request]), [result, result])

    def test_rejects_invalid_width_or_ids(self):
        with self.assertRaises(ValueError):
            self.ggml.pack(self.full[0][:-34])
        for ids in ((2, 2), (2, 1), (-1,), (47,)):
            with self.assertRaises(ValueError):
                DraftHead(self.ggml, self.full, ids)
        with self.assertRaises(ValueError):
            self.head.batch([Request([2], [1.0], 1)])


if __name__ == "__main__":
    unittest.main()
