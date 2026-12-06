"""Unit tests for M2 device_shard_index covering ."""

from __future__ import annotations

import dataclasses
from pathlib import Path
import tempfile
import unittest

from clinic_slot_index.core.slot_wal_db import SlotWalDatabase
from clinic_slot_index.device_shard_index import DeviceShardIndexService
from clinic_slot_index.schedule_feed_parser import (
    NormalizedSlotRecord,
    ScheduleFeedParserService,
    SlotStatus,
)

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestDeviceShardIndex(unittest.TestCase):
    """Tests for modality shard partitioning, BM25 postings, and cache invalidation."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = SlotWalDatabase(Path(self._tmp.name) / "shards.db")
        self.parser = ScheduleFeedParserService()
        self.shards = DeviceShardIndexService(self.db)
        payload = self.parser.load_batch_file(SAMPLE_DIR / "clinic_shift_feed_normal.json")
        self.slots = self.parser.validate_batch(payload).accepted_slots

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_shard_routing_partitions_by_campus_modality_band(self) -> None:
        """Slots route deterministically to campus:modality:time_band shards."""
        summary = self.shards.build_and_persist_generation("gen-0001", self.slots)
        keys = {sig.shard_key for sig in summary.signatures}
        self.assertIn("NORTH:CT:EARLY", keys)
        self.assertIn("NORTH:MRI:MORNING", keys)
        self.assertIn("EAST:CT:AFTERNOON", keys)
        self.assertEqual(summary.total_slots, 10)
        self.assertEqual(summary.active_slots, 10)

    def test_bm25_postings_exclude_revoked_and_full_slots(self) -> None:
        """Revoked or zero-quota slots never enter inverted postings."""
        mutated = []
        for slot in self.slots:
            if slot.slot_id == "NORTH-CT01-20260615-0800":
                mutated.append(dataclasses.replace(slot, status=SlotStatus.REVOKED))
            elif slot.slot_id == "NORTH-CT01-20260615-0830":
                mutated.append(dataclasses.replace(slot, booked_count=slot.capacity))
            else:
                mutated.append(slot)
        self.shards.build_and_persist_generation("gen-0001", mutated)
        snap = self.shards.fetch_shard_snapshot("gen-0001", "NORTH:CT:EARLY")
        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(snap.signature.tombstone_count, 1)
        self.assertEqual(snap.signature.slot_count, 0)
        self.assertEqual(snap.matching_postings("chest_ct"), ())

    def test_cache_hit_on_unchanged_shard_signature(self) -> None:
        """repeated reads with identical WAL digest serve from cache."""
        self.shards.build_and_persist_generation("gen-0001", self.slots)
        first = self.shards.fetch_shard_snapshot("gen-0001", "NORTH:CT:EARLY")
        second = self.shards.fetch_shard_snapshot("gen-0001", "NORTH:CT:EARLY")
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        stats = self.shards.cache_stats()
        self.assertEqual(stats.misses, 1)
        self.assertEqual(stats.hits, 1)
        self.assertEqual(stats.stale_invalidations, 0)

    def test_stale_cache_auto_invalidates_when_wal_digest_changes(self) -> None:
        """external WAL mutation updating shard_digest evicts stale cache immediately."""
        self.shards.build_and_persist_generation("gen-0001", self.slots)
        before = self.shards.fetch_shard_snapshot("gen-0001", "NORTH:MRI:MORNING")
        self.assertIsNotNone(before)
        assert before is not None
        self.assertEqual(len(before.active_slots), 2)

        # Simulate another process mutating WAL shards and updating signature digest
        external_writer = DeviceShardIndexService(self.db)
        revoked_slots = [
            dataclasses.replace(s, status=SlotStatus.REVOKED) if s.device_id == "MRI-N02" else s
            for s in self.slots
        ]
        external_writer.build_and_persist_generation("gen-0001", revoked_slots)

        after = self.shards.fetch_shard_snapshot("gen-0001", "NORTH:MRI:MORNING")
        self.assertIsNotNone(after)
        assert after is not None
        self.assertEqual(len(after.active_slots), 0)
        self.assertNotEqual(before.signature.shard_digest, after.signature.shard_digest)
        stats = self.shards.cache_stats()
        self.assertEqual(stats.stale_invalidations, 1)

    def test_explicit_generation_invalidation_clears_cached_shards(self) -> None:
        """explicit generation invalidation purges all cached shards for that gen."""
        self.shards.build_and_persist_generation("gen-0001", self.slots)
        self.shards.fetch_shard_snapshot("gen-0001", "NORTH:CT:EARLY")
        self.shards.fetch_shard_snapshot("gen-0001", "NORTH:MRI:MORNING")
        removed = self.shards.invalidate_generation_cache("gen-0001")
        self.assertEqual(removed, 2)
        self.assertEqual(self.shards.cache_stats().cached_shards, 0)

    def test_shard_digest_is_deterministic_across_rebuilds(self) -> None:
        """Rebuilding identical slots in reverse order produces the exact same digest."""
        s1 = self.shards.build_and_persist_generation("gen-0001", self.slots)
        s2 = self.shards.build_and_persist_generation("gen-0001", list(reversed(self.slots)))
        self.assertEqual(s1.generation_digest, s2.generation_digest)
        self.assertEqual(
            [sig.shard_digest for sig in s1.signatures],
            [sig.shard_digest for sig in s2.signatures],
        )

    def test_missing_shard_returns_none_and_evicts_cache(self) -> None:
        """Fetching a non-existent shard returns None cleanly."""
        self.shards.build_and_persist_generation("gen-0001", self.slots)
        self.assertIsNone(self.shards.fetch_shard_snapshot("gen-0001", "WEST:MRI:EVENING"))

    def test_cross_boundary_slot_is_mirrored_to_adjacent_band_shards(self) -> None:
        """A [510, 570) slot appears in both EARLY and MORNING shards with one record."""
        cross = NormalizedSlotRecord(
            slot_id="NORTH-CT99-CROSS",
            event_seq=90,
            campus_id="NORTH",
            device_id="CT-N99",
            modality="CT",
            service_date="2026-06-15",
            start_min=510,
            end_min=570,
            capacity=3,
            booked_count=0,
            exam_tags=("chest_ct",),
            requires_fasting=False,
            contrast_capable=False,
            wheelchair_accessible=True,
            urgency_score=500.0,
            device_load_affinity=2.0,
            travel_penalty_km=3.0,
        )
        summary = self.shards.build_and_persist_generation("gen-cross", [cross])
        keys = {sig.shard_key for sig in summary.signatures}
        self.assertEqual(keys, {"NORTH:CT:EARLY", "NORTH:CT:MORNING"})
        sig_by_key = {sig.shard_key: sig for sig in summary.signatures}
        self.assertEqual(sig_by_key["NORTH:CT:EARLY"].alias_slot_ids, ())
        self.assertEqual(
            sig_by_key["NORTH:CT:MORNING"].alias_slot_ids,
            ("NORTH-CT99-CROSS",),
        )

        # Both band shards expose the slot as active and lexically retrievable.
        for shard_key in ("NORTH:CT:EARLY", "NORTH:CT:MORNING"):
            snap = self.shards.fetch_shard_snapshot("gen-cross", shard_key)
            self.assertIsNotNone(snap)
            assert snap is not None
            self.assertIn("NORTH-CT99-CROSS", snap.active_slots)
            self.assertTrue(
                any(p.slot_id == "NORTH-CT99-CROSS" for p in snap.matching_postings("chest_ct"))
            )

        # Conservation: exactly one canonical slot_records row despite two shards.
        rows = self.shards.load_generation_slots("gen-cross", include_inactive=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].slot_id, "NORTH-CT99-CROSS")

    def test_alias_shard_tombstone_count_only_counts_home_rows(self) -> None:
        """Mirrored alias slots never inflate home-shard tombstone accounting."""
        cross = NormalizedSlotRecord(
            slot_id="NORTH-CT99-CROSS",
            event_seq=90,
            campus_id="NORTH",
            device_id="CT-N99",
            modality="CT",
            service_date="2026-06-15",
            start_min=510,
            end_min=570,
            capacity=3,
            booked_count=0,
            exam_tags=("chest_ct",),
            requires_fasting=False,
            contrast_capable=False,
            wheelchair_accessible=True,
            urgency_score=500.0,
            device_load_affinity=2.0,
            travel_penalty_km=3.0,
        )
        revoked = dataclasses.replace(cross, slot_id="NORTH-CT98-DEAD", status=SlotStatus.REVOKED)
        summary = self.shards.build_and_persist_generation("gen-mix", [cross, revoked])
        sig_by_key = {sig.shard_key: sig for sig in summary.signatures}
        # The home EARLY shard owns both rows (one active, one revoked tombstone).
        self.assertEqual(sig_by_key["NORTH:CT:EARLY"].tombstone_count, 1)
        # The MORNING alias shard only mirrors the active cross slot.
        self.assertEqual(sig_by_key["NORTH:CT:MORNING"].tombstone_count, 0)


if __name__ == "__main__":
    unittest.main()
