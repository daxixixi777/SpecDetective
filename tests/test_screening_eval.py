"""Small, fully local pairing checks; no CLI, model or persistent benchmark use."""
import importlib
import unittest
from unittest.mock import Mock, patch

audit = importlib.import_module("scripts.08_evaluate_screening")


def candidate(cid, letter, rank, n):
    ik = letter * 14
    return dict(identifier=cid, inchikey14=ik, inchikey=ik+"-ABCDEFGHIJ-N", rank=rank,
                grounded_in_tools=True, explained_peaks=n, score=0.8/rank)


def sample(sample_id, truth, candidates, split="in_db"):
    peak = dict(peak_id=sample_id, name="reference", split=split, adduct="[M+H]+", ion_mode="POSITIVE",
                precursor_mz=165., peaks=[[65., 10]], inchikey14=truth["inchikey14"], inchikey=truth["inchikey"])
    baseline = dict(peak, mode="C3", status="completed", ground_truth=peak,
                    telemetry={"status": "ok" if candidates else "no_candidates"},
                    prediction={"top5_candidates": candidates})
    return peak, baseline


def mock_screen(rows, status="tentative_candidates"):
    return dict(status=status, ppm=5., candidate_pool_truncated=False,
                candidates=[dict(r, c3_score=r["score"], c3_rank=r["rank"], rank=i)
                            for i, r in enumerate(rows, 1)])


class ScreeningEvalTests(unittest.TestCase):
    def setUp(self):
        self.first = candidate("1", "A", 1, 0)
        self.second = candidate("2", "B", 2, 1)
        self.db = Mock()
        self.db.search_by_precursor.return_value = [
            dict(Identifier=r["identifier"], InChIKey=r["inchikey"]) for r in (self.first, self.second)]

    def test_paired_corrections_and_full_key_disagreement(self):
        truth = dict(self.second, inchikey="B"*14 + "-ZZZZZZZZZZ-N")
        peaks, baseline = zip(sample("improved", truth, [self.first, self.second]),
                              sample("lost", self.first, [self.first, self.second]))
        with patch.object(audit, "screen_hrms", return_value=mock_screen([self.second, self.first])) as screen:
            report = audit.evaluate(peaks, baseline, self.db)
        self.assertNotIn("inchikey", screen.call_args.args[0])
        self.assertEqual(report["corrected_top1"], ["improved"])
        self.assertEqual(report["lost_top1"], ["lost"])
        self.assertEqual(report["in_db"]["screen"]["connectivity"]["top1"], 0.5)
        self.assertEqual(report["in_db"]["screen"]["full_key_agreement"]["top1"], 0)

    def test_unavailable_and_unpaired_data_are_not_screening_outcomes(self):
        peaks, baseline = zip(*(sample(str(i), self.first, [self.first, self.second]) for i in range(4)))
        baseline[2]["status"] = "failed"
        bad = mock_screen([self.second, dict(self.first, identifier="3")])
        with patch.object(audit, "screen_hrms", side_effect=[bad, RuntimeError("CLI failure")]):
            report = audit.evaluate(peaks, baseline[:3], self.db)
        self.assertEqual(report["coverage"], {"pair_failed": 2, "failed_c3": 1, "missing_c3": 1})
        self.assertEqual(report["paired"], 0)
        self.assertIsNone(report["in_db"]["screen"]["connectivity"]["top1"])

    def test_distinct_negative_outcomes_and_spurious_empty_cache(self):
        truth = candidate("3", "C", 1, 1)
        peaks, baseline = zip(*(sample(str(i), truth, [self.first] if i == 1 else [], "out_db")
                                for i in range(3)))
        self.db.get_by_first_block.return_value = None
        rows = self.db.search_by_precursor.return_value[:1]
        self.db.search_by_precursor.side_effect = [[], rows, rows]
        empty = mock_screen([], "no_candidates")
        with patch.object(audit, "screen_hrms", side_effect=[
            empty, mock_screen([self.first], "no_fragment_support"), empty
        ]):
            report = audit.evaluate(peaks, baseline, self.db)
        self.assertEqual(report["screen_status"]["out_db"], {"no_candidates": 1, "no_fragment_support": 1})
        self.assertEqual(report["coverage"]["pair_failed"], 1)
        self.assertEqual(report["in_db"]["c3"]["connectivity"]["n"], 0)
