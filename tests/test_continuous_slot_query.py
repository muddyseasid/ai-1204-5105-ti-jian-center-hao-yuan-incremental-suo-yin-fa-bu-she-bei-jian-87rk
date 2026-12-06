"""Regression tests for continuous-slot continuation, cross-band mirroring, and
pool-invariant ranking.

Covers the operational requirements:
- Continuation queries go through the existing query entry and only return slots
  never shown on a previous page.
- Removing an extreme or unrelated slot never distorts surviving slot rankings
  (fixed-reference channel scaling instead of candidate-pool min-max).
- Slots crossing an adjacent time-band boundary appear in both band shards without
  duplicate physical records, and full-scan retrieval de-duplicates them.
- All read-back acceptance runs through the same ExamQueryPlannerService entry used
  by the CLI and HTTP /api/query/slots handlers.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import tempfile
import unittest

from clinic_slot_index.core.slot_wal_db import SlotWalDatabase
from clinic_slot_index.device_shard_index import DeviceShardIndexService
from clinic_slot_index.exam_query_planner import (
    ExamQueryPlannerService,
    SlotQueryRequest,
    decode_continuation_cursor,
    encode_continuation_cursor,
)
from clinic_slot_index.schedule_feed_parser import NormalizedSlotRecord
from clinic_slot_index.slot_gen_switcher import SlotGenerationSwitcherService


def _slot(
    slot_id: str,
    event_seq: int,
    device_id: str,
    start_min: int,
    end_min: int,
    *,
    campus_id: str = "NORTH",
    modality: str = "CT",
    urgency_score: float = 500.0,
    device_load_affinity: float = 2.0,
    travel_penalty_km: float = 3.0,
    exam_tags: tuple[str, ...] = ("chest_ct",),
) -> NormalizedSlotRecord:
    return NormalizedSlotRecord(
        slot_id=slot_id,
        event_seq=event_seq,
        campus_id=campus_id,
        device_id=device_id,
        modality=modality,
        service_date="2026-06-15",
        start_min=start_min,
        end_min=end_min,
        capacity=4,
        booked_count=0,
        exam_tags=exam_tags,
        requires_fasting=False,
        contrast_capable=False,
        wheelchair_accessible=True,
        urgency_score=urgency_score,
        device_load_affinity=device_load_affinity,
        travel_penalty_km=travel_penalty_km,
    )


class TestCrossBandMirroring(unittest.TestCase):
    """A slot spanning adjacent bands must be visible from both band shards."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = SlotWalDatabase(Path(self._tmp.name) / "crossband.db")
        self.shards = DeviceShardIndexService(self.db)
        self.switcher = SlotGenerationSwitcherService(self.db, self.shards)
        self.planner = ExamQueryPlannerService(self.shards, self.switcher)
        # [510, 570) crosses the EARLY [420,540) / MORNING [540,720) boundary.
        self.cross = _slot("NORTH-CT01-CROSS", 1, "CT-N01", 510, 570)
        self.early = _slot("NORTH-CT02-EARLY", 2, "CT-N02", 480, 500)
        self.morning = _slot("NORTH-CT03-MORN", 3, "CT-N03", 600, 630)
        self.switcher.publish_generation(
            [self.cross, self.early, self.morning], source_batch_id="cross-seed"
        )
        self.gen_id = self.switcher.get_active_pointer().generation_id

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_boundary_slot_routes_to_both_adjacent_band_shards(self) -> None:
        self.assertEqual(
            self.shards.route_shard_keys(self.cross),
            ("NORTH:CT:EARLY", "NORTH:CT:MORNING"),
        )
        signatures = {s.shard_key: s for s in self.shards.list_shard_signatures(self.gen_id)}
        self.assertIn("NORTH:CT:EARLY", signatures)
        self.assertIn("NORTH:CT:MORNING", signatures)
        # Home shard keeps the canonical row; the adjacent band holds the alias.
        self.assertEqual(signatures["NORTH:CT:EARLY"].alias_slot_ids, ())
        self.assertEqual(
            signatures["NORTH:CT:MORNING"].alias_slot_ids,
            ("NORTH-CT01-CROSS",),
        )

    def test_boundary_slot_is_active_and_posted_in_both_shards(self) -> None:
        for shard_key in ("NORTH:CT:EARLY", "NORTH:CT:MORNING"):
            snap = self.shards.fetch_shard_snapshot(self.gen_id, shard_key)
            self.assertIsNotNone(snap)
            assert snap is not None
            self.assertIn("NORTH-CT01-CROSS", snap.active_slots)
            self.assertIn(
                "NORTH-CT01-CROSS",
                [p.slot_id for p in snap.matching_postings("chest_ct")],
            )

    def test_mirrored_slot_has_exactly_one_physical_record(self) -> None:
        rows = self.shards.load_generation_slots(self.gen_id, include_inactive=True)
        cross_rows = [row for row in rows if row.slot_id == "NORTH-CT01-CROSS"]
        self.assertEqual(len(cross_rows), 1)
        # The canonical physical row lives in the home (start-minute band) shard.
        self.assertEqual(self.shards.route_shard_key(cross_rows[0]), "NORTH:CT:EARLY")

    def test_full_scan_query_deduplicates_mirrored_slot_once(self) -> None:
        resp = self.planner.query_one(
            SlotQueryRequest(query_id="q-cross", exam_query="chest_ct", modality="CT", top_k=10)
        )
        ids = [hit.slot_id for hit in resp.hits]
        self.assertEqual(sorted(ids), sorted(["NORTH-CT01-CROSS", "NORTH-CT02-EARLY", "NORTH-CT03-MORN"]))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(resp.candidate_count, 3)

    def test_triple_band_span_mirrors_to_every_overlapped_shard(self) -> None:
        # [510, 750) crosses both the 540 and 720 boundaries.
        tri = _slot("NORTH-CT04-TRI", 4, "CT-N04", 510, 750)
        self.assertEqual(
            self.shards.route_shard_keys(tri),
            ("NORTH:CT:EARLY", "NORTH:CT:MORNING", "NORTH:CT:AFTERNOON"),
        )
        self.switcher.publish_generation(
            [self.cross, self.early, self.morning, tri], source_batch_id="tri"
        )
        gen_id = self.switcher.get_active_pointer().generation_id
        for shard_key in ("NORTH:CT:EARLY", "NORTH:CT:MORNING", "NORTH:CT:AFTERNOON"):
            snap = self.shards.fetch_shard_snapshot(gen_id, shard_key)
            self.assertIsNotNone(snap)
            assert snap is not None
            self.assertIn("NORTH-CT04-TRI", snap.active_slots)
        # Still one physical record per slot.
        rows = self.shards.load_generation_slots(gen_id)
        self.assertEqual(len(rows), 4)
        resp = self.planner.query_one(
            SlotQueryRequest(query_id="q-tri", exam_query="chest_ct", modality="CT", top_k=20)
        )
        self.assertEqual(resp.candidate_count, 4)

    def test_revoked_mirrored_slot_disappears_from_both_shards(self) -> None:
        from clinic_slot_index.outage_revoke_ctrl import (
            OutageRevocationRequest,
            OutageRevokeControllerService,
        )

        outage = OutageRevokeControllerService(self.db, self.shards, self.switcher)
        outage.revoke_device_outage(
            OutageRevocationRequest(
                outage_ticket_id="MAINT-CROSS-01",
                campus_id="NORTH",
                device_id="CT-N01",
                service_date="2026-06-15",
                window_start_min=500,
                window_end_min=600,
                reason_code="COOLING_REPAIR",
            )
        )
        gen_id = self.switcher.get_active_pointer().generation_id
        for shard_key in ("NORTH:CT:EARLY", "NORTH:CT:MORNING"):
            snap = self.shards.fetch_shard_snapshot(gen_id, shard_key)
            self.assertIsNotNone(snap)
            assert snap is not None
            self.assertNotIn("NORTH-CT01-CROSS", snap.active_slots)
            self.assertNotIn(
                "NORTH-CT01-CROSS",
                [p.slot_id for p in snap.matching_postings("chest_ct")],
            )
        resp = self.planner.query_one(
            SlotQueryRequest(query_id="q-rev", exam_query="chest_ct", modality="CT", top_k=10)
        )
        self.assertNotIn("NORTH-CT01-CROSS", [hit.slot_id for hit in resp.hits])


class TestContinuationPagination(unittest.TestCase):
    """Continuation queries through the existing entry return only unseen slots."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = SlotWalDatabase(Path(self._tmp.name) / "page.db")
        self.shards = DeviceShardIndexService(self.db)
        self.switcher = SlotGenerationSwitcherService(self.db, self.shards)
        self.planner = ExamQueryPlannerService(self.shards, self.switcher)
        slots = [
            _slot(f"NORTH-CT{idx:02d}-S{idx:02d}", idx + 1, f"CT-N{idx:02d}", 480 + 20 * idx, 500 + 20 * idx)
            for idx in range(7)
        ]
        # Distinct urgency values force a fully deterministic fused ordering.
        slots = [
            dataclasses.replace(s, urgency_score=400.0 + idx * 70.0)
            for idx, s in enumerate(slots)
        ]
        self.switcher.publish_generation(slots, source_batch_id="page-seed")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _all_pages(self, page_size: int) -> list[list[str]]:
        pages: list[list[str]] = []
        cursor = None
        while True:
            req = SlotQueryRequest(
                query_id="q-page",
                exam_query="chest_ct",
                modality="CT",
                top_k=page_size,
                continuation_cursor=cursor,
            )
            resp = self.planner.query_one(req)
            pages.append([hit.slot_id for hit in resp.hits])
            if not resp.has_more:
                self.assertIsNone(resp.next_continuation_cursor)
                break
            cursor = resp.next_continuation_cursor
            self.assertIsNotNone(cursor)
        return pages

    def test_pages_are_disjoint_and_cover_full_ranking(self) -> None:
        pages = self._all_pages(page_size=3)
        flat = [slot_id for page in pages for slot_id in page]
        self.assertEqual(len(flat), 7)
        self.assertEqual(len(set(flat)), 7)
        self.assertEqual([len(page) for page in pages], [3, 3, 1])

        # Same parameters without paging must produce the same total ordering.
        full = self.planner.query_one(
            SlotQueryRequest(query_id="q-full", exam_query="chest_ct", modality="CT", top_k=50)
        )
        self.assertEqual(flat, [hit.slot_id for hit in full.hits])

    def test_continuation_only_returns_previously_undisplayed_slots(self) -> None:
        first = self.planner.query_one(
            SlotQueryRequest(query_id="q1", exam_query="chest_ct", modality="CT", top_k=2)
        )
        seen = {hit.slot_id for hit in first.hits}
        second = self.planner.query_one(
            SlotQueryRequest(
                query_id="q1",
                exam_query="chest_ct",
                modality="CT",
                top_k=2,
                continuation_cursor=first.next_continuation_cursor,
            )
        )
        self.assertTrue(seen.isdisjoint({hit.slot_id for hit in second.hits}))
        # Ranks continue from the previous page instead of restarting at 1.
        self.assertEqual([hit.rank for hit in second.hits], [3, 4])

    def test_cursor_round_trip_is_opaque_base64(self) -> None:
        cursor = encode_continuation_cursor(4, "NORTH-CT01-S00")
        position, slot_id = decode_continuation_cursor(cursor)
        self.assertEqual((position, slot_id), (4, "NORTH-CT01-S00"))
        with self.assertRaises(ValueError):
            decode_continuation_cursor("!!!not-base64!!!")

    def test_stale_cursor_after_generation_change_is_rejected(self) -> None:
        first = self.planner.query_one(
            SlotQueryRequest(query_id="q-stale", exam_query="chest_ct", modality="CT", top_k=2)
        )
        cursor = first.next_continuation_cursor
        # Publish a new generation that removes one slot, shifting the result set.
        gen_id = self.switcher.get_active_pointer().generation_id
        slots = self.shards.load_generation_slots(gen_id)
        self.switcher.publish_generation(slots[:-1], source_batch_id="page-shrunk")
        with self.assertRaises(ValueError):
            self.planner.query_one(
                SlotQueryRequest(
                    query_id="q-stale",
                    exam_query="chest_ct",
                    modality="CT",
                    top_k=2,
                    continuation_cursor=cursor,
                )
            )

    def test_batch_path_paginates_identically_to_single_entry(self) -> None:
        req_page1 = SlotQueryRequest(query_id="qb", exam_query="chest_ct", modality="CT", top_k=3)
        single1 = self.planner.query_one(req_page1)
        batch1 = self.planner.query_batch([req_page1])
        self.assertEqual(batch1.responses[0].to_dict(), single1.to_dict())

        req_page2 = SlotQueryRequest(
            query_id="qb",
            exam_query="chest_ct",
            modality="CT",
            top_k=3,
            continuation_cursor=single1.next_continuation_cursor,
        )
        single2 = self.planner.query_one(req_page2)
        batch2 = self.planner.query_batch([req_page2])
        self.assertEqual(batch2.responses[0].to_dict(), single2.to_dict())
        self.assertTrue(
            {hit.slot_id for hit in single1.hits}.isdisjoint(
                {hit.slot_id for hit in single2.hits}
            )
        )


class TestPoolInvariantRanking(unittest.TestCase):
    """Removing an extreme/unrelated slot must not distort surviving ranks."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = SlotWalDatabase(Path(self._tmp.name) / "pool.db")
        self.shards = DeviceShardIndexService(self.db)
        self.switcher = SlotGenerationSwitcherService(self.db, self.shards)
        self.planner = ExamQueryPlannerService(self.shards, self.switcher)
        self.survivors = [
            _slot("SURV-A", 1, "CT-A", 480, 500, urgency_score=350.0),
            _slot("SURV-B", 2, "CT-B", 510, 530, urgency_score=650.0),
            _slot("SURV-C", 3, "CT-C", 600, 620, urgency_score=850.0),
        ]
        self.extreme = _slot("EXTREME-X", 4, "CT-X", 630, 650, urgency_score=10000.0)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_survivor_scores_and_order_unchanged_after_extreme_removed(self) -> None:
        # The non-lexical feature channels (urgency/load/travel) are raw slot
        # attributes normalized against fixed reference bounds, so they must be
        # identical regardless of which other slots share the candidate pool.
        # BM25 lexical weights are corpus statistics by definition (IDF depends on
        # document frequency); the fused ordering of the surviving slots must still
        # remain unchanged when the extreme slot is withdrawn.
        self.switcher.publish_generation(
            [*self.survivors, self.extreme], source_batch_id="pool-full"
        )
        req = SlotQueryRequest(query_id="q-pool", exam_query="chest_ct", modality="CT", top_k=10)
        before = self.planner.query_one(req)
        fixed_fields = (
            "urgency_norm",
            "load_balance_norm",
            "travel_affinity_norm",
        )
        before_by_id = {
            hit.slot_id: {f: hit.scores.to_dict()[f] for f in fixed_fields}
            for hit in before.hits
            if hit.slot_id.startswith("SURV")
        }
        before_order = [hit.slot_id for hit in before.hits if hit.slot_id.startswith("SURV")]

        self.switcher.publish_generation(self.survivors, source_batch_id="pool-trimmed")
        after = self.planner.query_one(req)
        after_order = [hit.slot_id for hit in after.hits]
        after_by_id = {
            hit.slot_id: {f: hit.scores.to_dict()[f] for f in fixed_fields}
            for hit in after.hits
        }
        self.assertEqual(before_order, after_order)
        self.assertEqual(after_order, ["SURV-C", "SURV-B", "SURV-A"])
        for slot_id, scores in before_by_id.items():
            self.assertEqual(after_by_id[slot_id], scores)

    def test_survivor_ranking_survives_unrelated_extreme_revoke(self) -> None:
        """End-to-end revoke of an extreme slot leaves the surviving order intact."""
        from clinic_slot_index.outage_revoke_ctrl import (
            OutageRevocationRequest,
            OutageRevokeControllerService,
        )

        self.switcher.publish_generation(
            [*self.survivors, self.extreme], source_batch_id="pool-full-2"
        )
        req = SlotQueryRequest(query_id="q-rev", exam_query="chest_ct", modality="CT", top_k=10)
        before_order = [hit.slot_id for hit in self.planner.query_one(req).hits]
        self.assertIn("EXTREME-X", before_order)

        outage = OutageRevokeControllerService(self.db, self.shards, self.switcher)
        outage.revoke_device_outage(
            OutageRevocationRequest(
                outage_ticket_id="MAINT-EXTREME-01",
                campus_id="NORTH",
                device_id="CT-X",
                service_date="2026-06-15",
                window_start_min=600,
                window_end_min=700,
                reason_code="REPAIR",
            )
        )
        after_order = [hit.slot_id for hit in self.planner.query_one(req).hits]
        self.assertNotIn("EXTREME-X", after_order)
        survivor_before = [slot_id for slot_id in before_order if slot_id.startswith("SURV")]
        self.assertEqual(survivor_before, after_order)

    def test_unrelated_filtered_slot_does_not_move_other_ranks(self) -> None:
        # A slot with a disjoint campus that the query filters out must not rescale
        # the in-pool candidates via any pool-relative statistics.
        unrelated = _slot(
            "EAST-UNRELATED",
            5,
            "CT-Z",
            480,
            500,
            campus_id="EAST",
            urgency_score=9999.0,
        )
        self.switcher.publish_generation(
            [*self.survivors, unrelated], source_batch_id="pool-with-unrelated"
        )
        req = SlotQueryRequest(
            query_id="q-north",
            exam_query="chest_ct",
            modality="CT",
            campus_id="NORTH",
            top_k=10,
        )
        resp = self.planner.query_one(req)
        ids = [hit.slot_id for hit in resp.hits]
        self.assertEqual(ids, ["SURV-C", "SURV-B", "SURV-A"])
        self.assertNotIn("EAST-UNRELATED", ids)


if __name__ == "__main__":
    unittest.main()
