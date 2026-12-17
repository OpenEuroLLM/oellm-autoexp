"""Small metadata fixtures for the Ditty no-reuse preflight."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.check_ditty_capacity import CapacityInputError, check_capacity


def _write_index(prefix: Path, lengths: list[int]) -> None:
    pointers = []
    offset = 0
    for length in lengths:
        pointers.append(offset)
        offset += length * 4  # dtype code 4: int32 tokens
    prefix.with_suffix(".bin").write_bytes(b"\0" * offset)
    prefix.with_suffix(".idx").write_bytes(
        b"MMIDIDX\0\0"
        + struct.pack("<Q", 1)
        + struct.pack("<B", 4)
        + struct.pack("<QQ", len(lengths), 2)
        + struct.pack(f"<{len(lengths)}i", *lengths)
        + struct.pack(f"<{len(lengths)}q", *pointers)
        + struct.pack("<2q", 0, len(lengths))
    )


class DittyCapacityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.first = root / "first"
        self.second = root / "second"
        self.mix = root / "mix.txt"
        self.mix.write_text(f"3 {self.first}\n1 {self.second}\n")
        _write_index(self.first, [4] * 5)
        _write_index(self.second, [2] * 5)
        self.config = SimpleNamespace(
            data_args_path=str(self.mix),
            data_path=None,
            dataloader_type="single",
            split="8,2,0",
            seq_length=2,
            train_iters=1,
            global_batch_size=4,
            mid_level_dataset_surplus=0.005,
        )

    def test_sufficient_weighted_mix_uses_only_train_split(self) -> None:
        report = check_capacity(self.config)
        self.assertTrue(report.sufficient)
        self.assertEqual(report.shards_checked, 2)
        self.assertEqual(report.available_tokens, 24)  # 4 of 5 sequences per shard
        self.assertEqual(report.required_tokens, 18)

    def test_per_shard_shortfall_fails_even_when_total_capacity_suffices(self) -> None:
        _write_index(self.second, [1] * 5)
        report = check_capacity(self.config)
        self.assertFalse(report.sufficient)
        self.assertEqual(report.available_tokens, 20)
        self.assertEqual(report.required_tokens, 18)
        self.assertEqual(report.deficits[0].prefix, self.second)
        self.assertEqual(report.deficits[0].available_tokens, 4)

    def test_repeated_prefix_is_rejected(self) -> None:
        self.mix.write_text(f"3 {self.first}\n1 {self.first}\n")
        with self.assertRaisesRegex(CapacityInputError, "Repeated source prefix"):
            check_capacity(self.config)


if __name__ == "__main__":
    unittest.main()
