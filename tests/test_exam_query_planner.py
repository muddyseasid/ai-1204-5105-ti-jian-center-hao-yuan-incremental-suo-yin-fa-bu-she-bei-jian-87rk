"""Unit tests for M4 exam_query_planner covering , , , and ."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

from clinic_slot_index.core.slot_wal_db import SlotWalDatabase
from clinic_slot_index.device_shard_index import DeviceShardIndexService
from clinic_slot_index.exam_query_planner import (
    ExamQueryPlannerService,
    SlotQueryRequest,
)
from clinic_slot_index.schedule_feed_parser import (
    NormalizedSlotRecord,
    ScheduleFeedParserService,
)
from clinic_slot_index.slot_gen_switcher import SlotGenerationSwitcherService

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestExamQueryPlanner(unittest.TestCase):
    """Tests for stable softmax, empty-set guard, scaling, and batch invariance."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = SlotWalDatabase(Path(self._tmp.name) / "query.db")
        self.parser = ScheduleFeedParserService()
        self.shards = DeviceShardIndexService(self.db)
        self.switcher = SlotGenerationSwitcherService(self.db, self.shards)
        self.planner = ExamQueryPlannerService(self.shards, self.switcher)
        payload = self.parser.load_batch_file(SAMPLE_DIR / "clinic_shift_feed_normal.json")
        self.slots = self.parser.validate_batch(payload).accepted_slots
        self.switcher.publish_generation(self.slots, source_batch_id="seed-normal")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_extreme_logits_do_not_overflow_or_produce_nan(self) -> None:
        """extreme logit_scale=50000 and small temperature produce finite probabilities summing to 1."""
        req = SlotQueryRequest(
            query_id="q-extreme",
            exam_query="chest_ct low_dose",
            modality="CT",
            logit_scale=50000.0,
            logit_temperature=0.25,
            top_k=5,
        )
        resp = self.planner.query_one(req)
        self.assertGreaterEqual(len(resp.hits), 2)
        probs = [hit.scores.selection_prob for hit in resp.hits]
        for prob in probs:
            self.assertTrue(math.isfinite(prob))
            self.assertGreaterEqual(prob, 0.0)
            self.assertLessEqual(prob, 1.0)
        self.assertAlmostEqual(sum(probs), 1.0, places=5)

    def test_empty_filter_result_returns_graceful_response(self) -> None:
        """zero matching slots returns empty hits with empty_reason and alternative count."""
        req = SlotQueryRequest(
            query_id="q-empty",
            exam_query="pet_amyloid_tracer",
            modality="CT",
            service_date="2026-06-15",
            top_k=5,
        )
        resp = self.planner.query_one(req)
        self.assertEqual(resp.hits, ())
        self.assertEqual(resp.candidate_count, 0)
        self.assertEqual(resp.empty_reason, "NO_MATCHING_ACTIVE_SLOTS")
        self.assertGreater(resp.alternative_modality_count, 0)

    def test_empty_genesis_generation_handled_safely(self) -> None:
        """querying an empty genesis index degrades gracefully without exceptions."""
        empty_db = SlotWalDatabase(Path(self._tmp.name) / "empty.db")
        empty_shards = DeviceShardIndexService(empty_db)
        empty_switcher = SlotGenerationSwitcherService(empty_db, empty_shards)
        empty_planner = ExamQueryPlannerService(empty_shards, empty_switcher)
        resp = empty_planner.query_one(SlotQueryRequest(query_id="q0", exam_query="chest_ct"))
        self.assertEqual(resp.hits, ())
        self.assertEqual(resp.empty_reason, "ACTIVE_GENERATION_EMPTY")

    def test_heterogeneous_channel_scale_normalization_preserves_bm25(self) -> None:
        """heterogeneous channels remain comparable under fixed reference scales.

        Production fusion normalizes each channel against fixed bounds instead of
        pool-relative min-max, so an extreme urgency=10000 value cannot mathematically
        collapse every other slot's urgency score to zero. The strong BM25 lexical
        match keeps a decisive absolute lexical advantage rather than being drowned
        by raw urgency magnitude.
        """
        slot_high_lex = NormalizedSlotRecord(
            slot_id="NORTH-CT01-LEX",
            event_seq=1,
            campus_id="NORTH",
            device_id="CT-N01",
            modality="CT",
            service_date="2026-06-15",
            start_min=480,
            end_min=510,
            capacity=4,
            booked_count=0,
            exam_tags=("coronary_cta", "chest_ct", "calcium_score", "low_dose"),
            requires_fasting=False,
            contrast_capable=True,
            wheelchair_accessible=True,
            urgency_score=100.0,
            device_load_affinity=4.0,
            travel_penalty_km=2.0,
        )
        slot_high_urg = NormalizedSlotRecord(
            slot_id="NORTH-CT01-URG",
            event_seq=2,
            campus_id="NORTH",
            device_id="CT-N01",
            modality="CT",
            service_date="2026-06-15",
            start_min=510,
            end_min=540,
            capacity=4,
            booked_count=0,
            exam_tags=("chest_ct",),
            requires_fasting=False,
            contrast_capable=True,
            wheelchair_accessible=True,
            urgency_score=10000.0,
            device_load_affinity=0.0,
            travel_penalty_km=15.0,
        )
        self.switcher.publish_generation([slot_high_lex, slot_high_urg], source_batch_id="scale-test")
        resp = self.planner.query_one(
            SlotQueryRequest(
                query_id="q-scale",
                exam_query="coronary_cta calcium_score chest_ct",
                modality="CT",
                top_k=2,
            )
        )
        by_id = {hit.slot_id: hit for hit in resp.hits}
        lex_hit = by_id["NORTH-CT01-LEX"]
        urg_hit = by_id["NORTH-CT01-URG"]

        # The extreme urgency slot saturates the fixed urgency bound at 1.0.
        self.assertEqual(urg_hit.scores.urgency_norm, 1.0)
        # The moderate slot retains an absolute, non-zero urgency score instead of
        # being pinned to 0.0 the way pool-relative min-max would force.
        self.assertGreater(lex_hit.scores.urgency_norm, 0.0)
        self.assertLess(lex_hit.scores.urgency_norm, 1.0)
        # BM25 still produces a strong absolute lexical signal for the richly tagged
        # slot, far above the single-tag slot, so the lexical channel is not drowned.
        self.assertGreater(
            lex_hit.scores.lexical_raw,
            urg_hit.scores.lexical_raw * 3.0,
        )
        self.assertGreater(lex_hit.scores.lexical_norm, urg_hit.scores.lexical_norm)

    def test_fixed_scale_normalization_is_invariant_to_candidate_pool(self) -> None:
        """Removing an extreme or unrelated slot never rescales surviving ranks."""
        survivor_a = NormalizedSlotRecord(
            slot_id="SURV-A",
            event_seq=1,
            campus_id="NORTH",
            device_id="CT-N01",
            modality="CT",
            service_date="2026-06-15",
            start_min=480,
            end_min=510,
            capacity=3,
            booked_count=0,
            exam_tags=("chest_ct", "low_dose"),
            requires_fasting=False,
            contrast_capable=False,
            wheelchair_accessible=True,
            urgency_score=400.0,
            device_load_affinity=2.0,
            travel_penalty_km=4.0,
        )
        survivor_b = NormalizedSlotRecord(
            slot_id="SURV-B",
            event_seq=2,
            campus_id="NORTH",
            device_id="CT-N01",
            modality="CT",
            service_date="2026-06-15",
            start_min=510,
            end_min=540,
            capacity=3,
            booked_count=0,
            exam_tags=("chest_ct", "low_dose"),
            requires_fasting=False,
            contrast_capable=False,
            wheelchair_accessible=True,
            urgency_score=800.0,
            device_load_affinity=3.0,
            travel_penalty_km=8.0,
        )
        extreme = NormalizedSlotRecord(
            slot_id="EXTREME-1",
            event_seq=3,
            campus_id="NORTH",
            device_id="CT-N01",
            modality="CT",
            service_date="2026-06-15",
            start_min=540,
            end_min=570,
            capacity=3,
            booked_count=0,
            exam_tags=("chest_ct", "low_dose"),
            requires_fasting=False,
            contrast_capable=False,
            wheelchair_accessible=True,
            urgency_score=10000.0,
            device_load_affinity=-5.0,
            travel_penalty_km=50.0,
        )
        self.switcher.publish_generation(
            [survivor_a, survivor_b, extreme], source_batch_id="pool-full"
        )
        req = SlotQueryRequest(query_id="q-pool", exam_query="chest_ct", top_k=5)
        before = self.planner.query_one(req)
        # selection_prob is a softmax over the whole returned pool and is therefore
        # distribution-relative by construction; BM25 lexical scores are corpus IDF
        # statistics. The raw feature channels normalized against fixed reference
        # bounds must be pool-invariant, and the surviving relative order must not
        # change when the extreme slot is withdrawn.
        ranking_fields = (
            "urgency_raw",
            "load_balance_raw",
            "travel_affinity_raw",
            "urgency_norm",
            "load_balance_norm",
            "travel_affinity_norm",
        )
        before_survivors = {
            hit.slot_id: {field: hit.scores.to_dict()[field] for field in ranking_fields}
            for hit in before.hits
            if hit.slot_id in {"SURV-A", "SURV-B"}
        }
        before_order = [hit.slot_id for hit in before.hits if hit.slot_id in {"SURV-A", "SURV-B"}]

        # Revoke the extreme slot in a new generation; the survivors keep identical
        # fixed-scale feature scores and their relative order.
        self.switcher.publish_generation(
            [survivor_a, survivor_b], source_batch_id="pool-trimmed"
        )
        after = self.planner.query_one(req)
        after_survivors = {
            hit.slot_id: {field: hit.scores.to_dict()[field] for field in ranking_fields}
            for hit in after.hits
        }
        after_order = [hit.slot_id for hit in after.hits]

        self.assertEqual(before_order, after_order)
        for slot_id, before_scores in before_survivors.items():
            self.assertEqual(after_survivors[slot_id], before_scores)

    def test_zero_span_channel_normalizes_without_division_by_zero(self) -> None:
        """identical raw scores across candidates normalize cleanly under fixed scale."""
        s1 = NormalizedSlotRecord(
            slot_id="S-EQ-1",
            event_seq=1,
            campus_id="NORTH",
            device_id="CT-N01",
            modality="CT",
            service_date="2026-06-15",
            start_min=480,
            end_min=510,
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
        s2 = NormalizedSlotRecord(
            slot_id="S-EQ-2",
            event_seq=2,
            campus_id="NORTH",
            device_id="CT-N01",
            modality="CT",
            service_date="2026-06-15",
            start_min=510,
            end_min=540,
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
        self.switcher.publish_generation([s1, s2], source_batch_id="equal-test")
        resp = self.planner.query_one(SlotQueryRequest(query_id="q-eq", exam_query="chest_ct", top_k=2))
        self.assertEqual(len(resp.hits), 2)
        # Equal raw urgency (500 on the fixed [0, 10000] scale) maps to the same
        # non-degenerate normalized value for both candidates; deterministic
        # start_min / slot_id tie-break keeps S-EQ-1 first.
        expected_urgency_norm = round(500.0 / 10000.0, 6)
        self.assertEqual(resp.hits[0].scores.urgency_norm, expected_urgency_norm)
        self.assertEqual(resp.hits[1].scores.urgency_norm, expected_urgency_norm)
        self.assertEqual(resp.hits[0].slot_id, "S-EQ-1")

    def test_legacy_pool_relative_minmax_keeps_zero_span_guard(self) -> None:
        """the diagnostic pool-relative min-max helper still maps constant inputs to 0.5."""
        from clinic_slot_index.exam_query_planner.ranker_engine import normalize_channel_scores

        self.assertEqual(normalize_channel_scores([500.0, 500.0]), [0.5, 0.5])
        self.assertEqual(normalize_channel_scores([]), [])
        self.assertEqual(
            normalize_channel_scores([1.0, 3.0]),
            [0.0, 1.0],
        )

    def test_batch_invariance_matches_single_query_exactly(self) -> None:
        """query_batch produces bit-identical rankings and scores as query_one regardless of order."""
        q1 = SlotQueryRequest(query_id="q1", exam_query="chest_ct low_dose", modality="CT", top_k=5)
        q2 = SlotQueryRequest(query_id="q2", exam_query="brain_mri 3t_high_res", modality="MRI", top_k=5)
        q3 = SlotQueryRequest(query_id="q3", exam_query="abdominal_us fasting_checkup", modality="ULTRASOUND", top_k=5)

        single_1 = self.planner.query_one(q1)
        single_2 = self.planner.query_one(q2)
        single_3 = self.planner.query_one(q3)

        batch_fwd = self.planner.query_batch([q1, q2, q3])
        batch_rev = self.planner.query_batch([q3, q1, q2])

        self.assertEqual(batch_fwd.responses[0].to_dict(), single_1.to_dict())
        self.assertEqual(batch_fwd.responses[1].to_dict(), single_2.to_dict())
        self.assertEqual(batch_fwd.responses[2].to_dict(), single_3.to_dict())

        by_id_rev = {r.query_id: r.to_dict() for r in batch_rev.responses}
        self.assertEqual(by_id_rev["q1"], single_1.to_dict())
        self.assertEqual(by_id_rev["q2"], single_2.to_dict())
        self.assertEqual(by_id_rev["q3"], single_3.to_dict())

    def test_clinical_hard_filters_contrast_fasting_and_window(self) -> None:
        """Contrast, fasting, and time-window predicates exclude ineligible slots."""
        req = SlotQueryRequest(
            query_id="q-filter",
            exam_query="chest_ct",
            modality="CT",
            require_contrast=True,
            require_fasting=True,
            earliest_min=500,
            latest_min=550,
            top_k=5,
        )
        resp = self.planner.query_one(req)
        self.assertEqual([h.slot_id for h in resp.hits], ["NORTH-CT01-20260615-0830"])


if __name__ == "__main__":
    unittest.main()
