"""Offline checks of MetFrag peak provenance, scope and ambiguity handling."""
from __future__ import annotations

import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

from src.tools.metfrag_tool import (
    compare_fragment_evidence,
    format_metfrag_for_agent,
    run_metfrag_scoring,
)


def row(cid, matches, count, score=1.0):
    return dict(identifier=cid, inchikey14=cid * 14, inchikey=cid * 14 + "-ABCDEFGHIJ-N",
                name="candidate", smiles="C", formula="CH4", mass_error_ppm=1.0,
                fragmenter_score=score, c2_score=score, peaks_used=3, explained_peaks=count,
                explained_peak_list=matches, pubmed_count=500, patent_count=1, is_pfas=False)


class FragmentEvidenceTests(unittest.TestCase):
    def setUp(self):
        # The logged intensities are rescaled by Java and must not be used as peak areas.
        self.rows = [row("1", "50.1_999.0;75.25_666.0", 2),
                     row("2", "50.1_999.0", 1, 0.5), row("3", "NA", 0, 0)]
        self.raw = dict(status="ok", precursor_mz=150.0, scored_candidates=self.rows,
                        input_peaks=[[50.1, 300], [75.25, 200], [101.4, 100], [149.999, 1000]])

    def test_evidence_compares_only_returned_candidates_on_original_input(self):
        prior = deepcopy(self.raw)
        result = format_metfrag_for_agent(self.raw, top_k=2)
        self.assertTrue(result["top_candidates_truncated"])
        self.assertEqual(result["fragment_comparison"]["shared_peak_ids"], ["p1"])
        self.assertEqual(result["fragment_comparison"]["unexplained_peak_ids"], ["p3"])
        self.assertNotIn("p4", result["fragment_comparison"]["peaks"])
        a, b = result["top_candidates"]
        self.assertEqual(a["exclusive_peak_ids"], ["p2"])
        self.assertEqual(b["exclusive_peak_ids"], [])
        self.assertAlmostEqual(a["explained_intensity_fraction"], 5/6, places=6)
        self.assertEqual(b["explained_intensity_fraction"], 0.5)
        self.assertNotIn("pubmed_count", a)
        self.assertEqual(a["inchikey"], self.rows[0]["inchikey"])
        self.assertIsNone(format_metfrag_for_agent(self.raw, 1)["top_candidates"][0]["exclusive_peak_ids"])
        self.assertEqual(self.raw, prior)

    def test_missing_inconsistent_or_unmappable_assignments_cannot_establish_exclusivity(self):
        zero = compare_fragment_evidence(self.raw, self.rows)["by_cid"]["3"]
        self.assertEqual(zero["peak_evidence_status"], "ok")
        self.assertEqual(zero["explained_intensity_fraction"], 0)
        for value in [None, "NA", "50.1_999.0;75.25_666", "50.1_999;50.1_999", "50.1002_999", "x_999"]:
            with self.subTest(value=value):
                self.rows[1]["explained_peak_list"] = value
                data = compare_fragment_evidence(self.raw, self.rows)
                self.assertIsNone(data["by_cid"]["2"]["matched_peak_ids"])
                self.assertIsNone(data["by_cid"]["2"]["explained_intensity_fraction"])
                self.assertIsNone(data["by_cid"]["1"]["exclusive_peak_ids"])
                self.assertIsNone(data["fragment_comparison"]["unexplained_peak_ids"])

    def test_duplicate_mass_at_java_precision_is_ambiguous(self):
        self.raw["input_peaks"].append([50.1000001, 7])
        data = compare_fragment_evidence(self.raw, self.rows)
        self.assertEqual(data["by_cid"]["1"]["peak_evidence_status"], "ambiguous")

    def test_long_peak_list_is_complete_before_display_limit(self):
        peaks = [[float(mz), 10] for mz in range(50, 100)]
        matches = ";".join(f"{mz}_999.0" for mz, _ in peaks)
        db = Mock()
        db.search_candidates.return_value = [dict(Identifier="1", FirstBlock="A"*14,
            CompoundName="example", InChIKey="A"*14+"-ABCDEFGHIJ-N", SMILES="C",
            MonoisotopicMass=16, MolecularFormula="CH4")]
        java = {"1":dict(explained_peaks=len(peaks),fragmenter_score=1.0,peaks_used=len(peaks),
                         explained_peak_list=matches)}
        with patch("src.tools.metfrag_tool._run_metfrag_cli_on_candidates", return_value=(java, [])):
            raw = run_metfrag_scoring(db, 150., "[M+H]+", peaks, max_candidates=1, use_cache=False)
        result = format_metfrag_for_agent(raw)
        self.assertTrue(result["candidate_pool_truncated"])
        self.assertFalse(result["top_candidates_truncated"])
        self.assertTrue(result["fragment_comparison"]["peaks_truncated"])
        item = result["top_candidates"][0]
        self.assertEqual(item["matched_peak_count"], 50)
        self.assertEqual(item["explained_intensity_fraction"], 1.0)
        self.assertEqual(len(item["matched_peak_ids"]), 24)
        full = compare_fragment_evidence(raw, raw["scored_candidates"])
        self.assertEqual(len(full["by_cid"]["1"]["matched_peak_ids"]), 50)
