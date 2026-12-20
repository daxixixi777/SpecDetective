"""Offline regression tests. No credentials, remote API calls or changes to the benchmark."""
from __future__ import annotations

import json
import runpy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from src.agent.llm_client import DualAPIClient
from src.agent.prompts import build_agent_system_prompt
from src.agent.spec_detective import _unknown_message, run_spec_detective, run_c1_pure_llm
from src.config import APIConfig, PROJECT_ROOT
from src.eval.metrics import evaluate_method, extract_poster_cases, find_truth_rank
from src.experiments import Checkpoint, read_records, run_folder
from src.records import failed_record, is_success
from src.tools.formula_tool import infer_molecular_formulas
from src.tools.metfrag_tool import dedup_by_inchikey14, run_metfrag_scoring
from src.tools.spectral_tool import _analog_cache_key
from src.tools.toolbox import PeakToolbox
from src.utils.chemistry import detect_spectral_cues, is_oecd_pfas

CONFIG = APIConfig("deepseek", "https://example.invalid", "dummy", "deepseek-flash",
                   "max", 0.0, 131072, 900, 1)
PEAK = dict(peak_id="OUT_001_MSBNK-secret", split="out_db", inchikey14="A" * 14, name="SECRET",
            category="PFAS", formula="C4H8", precursor_mz=120.0062282, ion_mode="NEGATIVE",
            adduct="[M-H]-", peaks=[[100., 1000.]])
ROW = dict(Identifier="1", FirstBlock="A" * 14, CompoundName="Known", MolecularFormula="C4H8",
           SMILES="C1CCC1", PubMed_Count=75, Patent_Count=10, MonoisotopicMass=119.0)
ABSTAIN = dict(schymanski_level="Level 5", predicted_formula="", top5_candidates=[],
               evidence_chain=["No suitable candidates"], reasoning="Unresolved formula")
PICK = dict(identifier="1", rationale="observed fragments")
ANSWER = dict(ABSTAIN, schymanski_level="Level 3", predicted_formula="C4H8", top5_candidates=[PICK])
SEARCH = "search_pubchemlite_candidates"
SUBMIT = "submit_identification"


def response(tool=None, args=None, *, content="", finish=None):
    calls = []
    if tool:
        raw = args if isinstance(args, str) else json.dumps(args or {})
        calls.append(NS(id="call", type="function", function=NS(name=tool, arguments=raw)))
    msg = NS(tool_calls=calls, content=content, reasoning_content="history-test-marker")
    return NS(choices=[NS(message=msg, finish_reason=finish or ("tool_calls" if tool else "stop"))],
              model=CONFIG.model, usage=NS(prompt_tokens=10, completion_tokens=5, total_tokens=15))


def client(*replies):
    with patch("src.agent.llm_client.OpenAI") as sdk:
        api = DualAPIClient(CONFIG)
    sdk.return_value.chat.completions.create.side_effect = list(replies)
    return api


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.db = Mock()
        self.db.search_by_precursor.return_value = [ROW]
        self.db.search_candidates.return_value = [ROW]

    def test_blind_input(self):
        original = _unknown_message(PEAK)
        self.assertNotIn("SECRET", original)
        self.assertNotIn("OUT_", original)
        self.assertEqual(original, _unknown_message(dict(PEAK, peak_id="IN_002_X", split="in_db",
                                                        db_id="SECRET", category="X", name="unrelated",
                                                        inchikey14="C" * 14, formula="X")))

    def test_thinking_history_and_final_auto(self):
        api = client(response(SEARCH), response(content="use tools"), response(SUBMIT, ANSWER))
        result = run_spec_detective(dict(PEAK, split="in_db"), api, self.db, max_steps=3)
        self.assertTrue(is_success(result))
        self.assertEqual(find_truth_rank(result), 1)
        self.assertEqual(result["prediction"]["top5_candidates"][0]["name"], "Known")
        self.assertNotIn("history-test-marker", json.dumps(result))
        last = api.client.chat.completions.create.call_args.kwargs
        self.assertEqual(last["tool_choice"], "auto")
        self.assertEqual(last["extra_body"]["thinking"]["type"], "enabled")
        self.assertEqual(last["reasoning_effort"], "max")
        self.assertEqual(last["max_tokens"], 131072)
        self.assertNotIn("temperature", last)
        history = [m for m in last["messages"] if m["role"] == "assistant"]
        self.assertEqual([m["reasoning_content"] for m in history[:2]], ["history-test-marker"] * 2)

    def test_no_silent_downgrade(self):
        api = client(RuntimeError("unsupported reasoning_effort"))
        r = run_spec_detective(PEAK, api, self.db)
        self.assertFalse(is_success(r))
        self.assertEqual(api.client.chat.completions.create.call_count, 1)
        with self.assertRaises(ValueError):
            DualAPIClient(replace(CONFIG, reasoning_effort="low"))

    def test_failures_are_not_rejections(self):
        for last in (TimeoutError(), response(SUBMIT, ABSTAIN, finish="length"),
                     response(SUBMIT, "{bad"), response(SUBMIT, "[]"), response(SUBMIT, {}),
                     response(SUBMIT, dict(ABSTAIN, schymanski_level="Level 4")),
                     response(content="no submission")):
            with self.subTest(last=last):
                result = run_spec_detective(PEAK, client(response(SEARCH), last), self.db, max_steps=2)
                self.assertFalse(is_success(result))
                self.assertIsNone(result["prediction"]["schymanski_level"])
                metrics = evaluate_method([result])
                self.assertEqual(metrics["coverage"]["failed"], 1)
                self.assertIsNone(metrics["out_db_rejection"]["rejection_rate_level4_5"])
                self.assertEqual(metrics["out_db_rejection"]["rejection_rate_all_planned"], 0)
                self.assertFalse(extract_poster_cases([result], [])["out_db_rejection"])

    def test_valid_rejection_with_incomplete_coverage(self):
        result = run_spec_detective(PEAK, client(response(SEARCH), response(SUBMIT, ABSTAIN)), self.db)
        other = dict(PEAK, peak_id="out2")
        planned = [PEAK, other, dict(PEAK, peak_id="out3")]
        metrics = evaluate_method([result, failed_record(other, "A1", "timeout")], planned)
        self.assertEqual(metrics["out_db_rejection"]["rejection_rate_level4_5"], 1)
        self.assertEqual(metrics["out_db_rejection"]["rejection_rate_all_planned"], 0.3333)
        self.assertEqual(metrics["coverage"], dict(planned=3, failed=1, missing=1, completed=1))

    def test_unknown_mixed_and_duplicate_candidates(self):
        for picks in ([dict(PICK, identifier="777")], [dict(PICK, inchikey14="B" * 14)],
                      [PICK, PICK], [dict(PICK, rank=None)], [None]):
            result = run_spec_detective(PEAK, client(response(SEARCH),
                    response(SUBMIT, dict(ANSWER, top5_candidates=picks))), self.db, max_steps=2)
            self.assertFalse(is_success(result))
            self.assertIsNone(find_truth_rank(result))

    def test_correction_preserves_provenance_violation(self):
        bad = dict(ANSWER, top5_candidates=[dict(PICK, identifier="12")])
        result = run_spec_detective(dict(PEAK, split="in_db"), client(
            response(SEARCH), response(SUBMIT, bad), response(SUBMIT, ANSWER)), self.db)
        self.assertTrue(is_success(result))
        stats = evaluate_method([result])
        self.assertEqual(stats["hallucination_rate"], 1.0)
        self.assertEqual(stats["candidate_provenance"]["invalid_candidate_rate"], 0.5)
        self.assertEqual(extract_poster_cases([result], [])["a1_beats_c3"], [])
        with self.assertRaises(ValueError):
            evaluate_method([result, result])

    def test_a2_and_knowledge_scope(self):
        tb = PeakToolbox(PEAK, self.db)
        with self.assertRaises(ValueError):
            tb.execute("get_exposure_knowledge", {"identifiers": ["1"]})
        self.db.get_by_identifiers.assert_not_called()
        tb = PeakToolbox(PEAK, self.db, enable_knowledge=False)
        self.assertNotIn("get_exposure_knowledge", json.dumps(tb.get_openai_tools()))
        self.assertNotIn("pubmed", build_agent_system_prompt(True, False).lower())
        self.assertNotIn("pubmed", json.dumps(tb.execute(SEARCH, {})).lower())
        self.assertIn("error", tb.execute("get_exposure_knowledge", {"identifiers": ["1"]}))

    def test_mixed_unknown_and_duplicate_preserves_audit(self):
        bad = dict(ANSWER, top5_candidates=[dict(PICK, identifier="unknown"), PICK, PICK])
        r = run_spec_detective(PEAK, client(response(SEARCH), response(SUBMIT, bad)), self.db, max_steps=2)
        self.assertEqual(r["status"], "failed")
        self.assertEqual(evaluate_method([r])["candidate_provenance"]["violating_candidates"], 1)
        self.assertEqual(r["submission_attempts"][0]["duplicates"][0]["rank"], 3)

    def test_diagnostic_peak_requires_manual_review(self):
        hit = dict(identifier="1", inchikey14="A"*14, formula="C4H8", matched_peak_count=1,
                   name="example", fragmenter_score=1.0, explained_peaks=1,
                   peak_evidence_status="ok", exclusive_peak_ids=["p1"])
        other = dict(hit, identifier="2", inchikey14="B"*14, exclusive_peak_ids=[])
        res = dict(status="ok", ppm=5.0, top_candidates=[hit,other],
                   fragment_comparison=dict(complete=True,peaks={"p1":[100.,1000.]}))
        answer = dict(ANSWER, schymanski_level="Level 2b", diagnostic_peak_ids=["p1"])
        with patch("src.tools.toolbox.run_metfrag_scoring"), \
                patch("src.tools.toolbox.format_metfrag_for_agent",return_value=res):
            reply = client(response("run_metfrag_scoring"), response(SUBMIT,answer))
            r = run_spec_detective(PEAK,reply,self.db,max_steps=2)
        self.assertTrue(is_success(r),r["telemetry"].get("error"))
        self.assertEqual(r["prediction"]["schymanski_level"],"Level 3")
        audit = r["prediction"]["evidence_audit"]
        self.assertEqual(audit["proposed_level"],"Level 2b")
        self.assertIn("p1",audit["cited_peaks"])
        self.assertTrue(audit["review_required"])
        self.assertEqual(evaluate_method([r])["screening_diagnostics"]["proposed_level2b_out_db"],1)

    def test_uncompared_mass_hit_is_flagged_for_review(self):
        reply = client(response(SEARCH),response(SUBMIT,ANSWER))
        r = run_spec_detective(PEAK,reply,self.db,max_steps=2)
        self.assertTrue(r["prediction"]["evidence_audit"]["review_required"])

    def test_c1_independent_validation(self):
        for fail in (response(content="{bad"), response(content="{}", finish="length"), TimeoutError()):
            result = run_c1_pure_llm(PEAK, client(fail), self.db)
            self.assertFalse(is_success(result))
            self.assertIsNone(evaluate_method([result])["hallucination_rate"])
        c1 = dict(ANSWER)
        c1.pop("evidence_chain")
        c1["top5_candidates"] = [dict(rank=1, name="Known", formula="C4H8", smiles="bad", inchikey14="A"*14)]
        r = run_c1_pure_llm(PEAK, client(response(content=json.dumps(c1))), self.db)
        self.assertTrue(is_success(r))
        self.assertEqual(evaluate_method([r])["c1_chemical_check"]["unsupported_rate"], 1)
        self.assertIsNone(find_truth_rank(r))
        self.db.search_candidates.assert_called_once()


class ToolTests(unittest.TestCase):
    def test_hf_and_pfas(self):
        cues = detect_spectral_cues(120.0062282, "[M-H]-", [[100., 1000.]])
        self.assertEqual(cues["notable_neutral_losses"][0]["formula"], "HF")
        self.assertTrue(is_oecd_pfas("CC(F)(F)F"))
        self.assertFalse(is_oecd_pfas("CC(F)(F)Cl"))
        self.assertIsNone(is_oecd_pfas(None, "C2F4"))

    def test_ties_invariant_to_literature(self):
        for count in (0, 999):
            rows = [dict(identifier=name, inchikey14=name*14, c2_score=1.0,
                         explained_peaks=4, pubmed_count=pm) for name, pm in (("B", count), ("A", 5))]
            self.assertEqual(dedup_by_inchikey14(rows, "c2_score")[0]["identifier"], "A")

    def test_java_failure_does_not_create_a_ranking(self):
        db = Mock()
        db.search_candidates.return_value = [ROW]
        with patch("src.tools.metfrag_tool._run_metfrag_cli_on_candidates", side_effect=TimeoutError()):
            result = run_metfrag_scoring(db, 120., "[M-H]-", PEAK["peaks"], use_cache=False)
            self.assertEqual(result["status"], "metfrag_error")
            self.assertEqual(result["scored_candidates"], [])

    def test_formula_cache_and_no_prior(self):
        db = Mock()
        db.search_candidates.return_value = [ROW]
        def formulas(k):
            return infer_molecular_formulas(120., "[M-H]-", PEAK["peaks"], top_k=k, pubchemlite_db=db)
        with tempfile.TemporaryDirectory() as d, patch("src.tools.formula_tool.MSBUDDY_CACHE_DIR", Path(d)), \
                patch("src.tools.formula_tool._infer_with_msbuddy", side_effect=[TimeoutError(), [{}], [{}]*5]) as f:
            self.assertIn("error", formulas(1)["engine_status"])
            self.assertEqual(len(formulas(1)["msbuddy_top_formulas"]), 1)
            self.assertEqual(len(formulas(5)["msbuddy_top_formulas"]), 5)
            self.assertNotIn("pubmed", json.dumps(formulas(5)).lower())
            self.assertEqual(f.call_count, 3)

    def test_analog_cache_discriminates_full_signature(self):
        peaks = [[1., 100.]] * 110
        with tempfile.TemporaryDirectory() as d:
            ref = Path(d) / "ref"
            ref.write_bytes(b"one")
            def key(p=peaks, tol=0.01, n=2):
                return _analog_cache_key(120., "[M-H]-", p, 5, 150., tol, n, ref)
            keys = {key(), key(peaks + [[2., 3.]]), key(tol=.005), key(n=3)}
            ref.write_bytes(b"two files")
            keys.add(key())
            self.assertEqual(len(keys), 5)


class RunnerTests(unittest.TestCase):
    def test_resume_and_config_isolation(self):
        db = Mock()
        db.search_by_precursor.return_value = []
        result = run_spec_detective(PEAK, client(response(SEARCH), response(SUBMIT, ABSTAIN)), db)
        other = dict(PEAK, peak_id="new")
        peaks = [PEAK, other]
        with tempfile.TemporaryDirectory() as d, patch("src.experiments.RESULTS_DIR", Path(d)), \
                patch("src.experiments.file_hash", return_value="mock"):
            folder = run_folder(peaks, cfg=CONFIG)
            self.assertNotEqual(folder, run_folder(peaks, cfg=replace(CONFIG, model="different")))
            self.assertNotEqual(folder, run_folder([PEAK], cfg=CONFIG))
            self.assertNotIn("dummy", (folder / "manifest.json").read_text())
            cp = Checkpoint(folder, "A1", peaks)
            cp.add(result)
            cp.add(failed_record(other, "A1", "failed"))
            cp.save()
            self.assertEqual(Checkpoint(folder, "A1", peaks).todo, [other])
            self.assertEqual(len(read_records(folder, "A1", peaks)), 2)
            self.assertEqual(len(Checkpoint(folder, "A1", peaks, fresh=True).todo), 2)

    def test_paired_coverage(self):
        matched = runpy.run_path(str(PROJECT_ROOT / "scripts/06_evaluate_and_plot.py"))["matched_records"]
        ok = dict(mode="C2", peak_id="p", telemetry={"status": "ok"})
        failed = failed_record(dict(PEAK, peak_id="p"), "A1", "failed")
        subset = matched({"C2": [ok], "A1": [failed]})
        self.assertEqual(subset, {"C2": [], "A1": []})


if __name__ == "__main__":
    unittest.main()
