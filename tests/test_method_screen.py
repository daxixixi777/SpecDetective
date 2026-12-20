"""Guard against treating reported channel labels as discriminating raw spectra."""
import unittest
from unittest.mock import patch

from src.tools import method_screen as methods


def lc_mrm(*pairs, **kw):
    return methods.screen_methods("lc-mrm", transitions=pairs,
                                  polarity="negative", ion_source="ESI", **kw)


def row(record_id, q3, **overrides):
    return {
        "Record_ID": record_id, "Source_Key": "a", "InChIKey": "UZUFPBIDKMEQEQ-UHFFFAOYSA-N",
        "CAS Registry Number": "375-95-1", "Molecular Entity Name": "PFNA", "Molecular Formula": "C9HF17O2",
        "Acquisition Mode": "MRM", "Ion Source Type": "ESI", "Ionization Type": "Negative",
        "Adduct Type": "[M-H]-", "MS Level": "MS/MS", "Selected Ion m/z": "463",
        "Characteristic m/z": str(q3), "Quality Rating": "A_REFERENCE_READY",
        "Acquisition_Semantics_Status": "NOT_FLAGGED_BY_RELEASE_CHECKS",
        "Detection_Channel_Granularity_Status": "SINGLE_VALUE_OR_BLANK",
        "Identity_Specificity_Status": "NOT_FLAGGED_BY_RELEASE_CHECKS",
        "Identity_QC_Status": "PASS_NO_BLOCKING_CONFLICT_DETECTED",
        "Atomic_Transition_QC_Status": "PASS_ATOMIC_TRANSITION_RULE",
        "Retention Time": "6.10 min", **overrides,
    }


class MethodScreenTests(unittest.TestCase):
    def test_does_not_invent_a_paired_channel_or_merge_different_methods(self):
        for difference in ({"Source_Key": "b"}, {"Retention Time": "3.10 min"},
                           {"Acquisition Mode": "SWATH"}, {"Selected Ion m/z": "463, 464"},
                           {"Characteristic m/z": "219, 419"}, {"Ionization Type": "Positive"},
                           {"Ion Source Type": ""}, {"Adduct Type": "[M+H]+"},
                           {"Identity_Specificity_Status": "IDENTITY_AGGREGATION_CAUTION"}):
            rows = [row("LCM-1", 219), row("LCM-2", 419, **difference)]
            with self.subTest(difference=difference), patch.object(
                    methods, "_tables", return_value=(rows, {"a": "alias", "b": "alias"})):
                self.assertEqual(lc_mrm((463, 219), (463, 419))["status"], "no_match")

    def test_overlap_needs_distinct_settings_and_preserves_tolerance_boundary(self):
        rows = [row("LCM-1", 219), row("LCM-2", 219)]
        with patch.object(methods, "_tables", return_value=(rows, {"a": "a"})):
            self.assertEqual(lc_mrm((463, 219.1), (463, 219), tolerance_da=0.1)["status"], "no_match")
            rows.append(row("LCM-3", 219.2))
            res = lc_mrm((463, 219.1), (463, 219), tolerance_da=0.1)
            matched = res["candidates"][0]["evidence"][0]["matches"]
            self.assertEqual([m["reported"][1] for m in matched], [219.2, 219.0])
            self.assertEqual(lc_mrm((463, 219.1))["status"], "no_match")

    def test_ambiguous_input_fails_before_table_access(self):
        for kwargs in (dict(ions=[219]), dict(transitions=[(463, float("nan"))]),
                       dict(transitions=[(463, -1)]), dict(transitions=[(463, 219)], ions=[219]),
                       dict(transitions=[(463, 219)], polarity="negative", ion_source="ESI", adduct="[M+H]+"),
                       dict(transitions=[(463, 219)], ion_source="ESI"),
                       dict(transitions=[(463, 219)], polarity="negative")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                methods.screen_methods("lc-mrm", **kwargs)
        with self.assertRaises(ValueError):
            methods.screen_methods("gc-mrm", transitions=[(149, 65)])

    @unittest.skipUnless(methods._PACKAGE.is_dir(), "Optional method dataset not installed")
    def test_rc3_shared_ei_channel_and_non_ei_coverage(self):
        args = {"transitions": [(149, 65)]}
        result = methods.screen_methods("gc-mrm", ion_source="EI", limit=3, **args)
        self.assertEqual(result["candidate_count"], 7)
        self.assertTrue(result["truncated"])
        self.assertEqual(len(result["candidates"]), 3)
        for item in result["candidates"]:
            self.assertEqual(item["evidence"][0]["source_key"], "10.1002/jssc.201401001")
        self.assertEqual(methods.screen_methods("gc-mrm", ion_source="NCI", **args)["status"], "no_coverage")

    @unittest.skipUnless(methods._PACKAGE.is_dir(), "Optional method dataset not installed")
    def test_rc3_lc_paired_settings_and_single_stage_lists(self):
        result = lc_mrm((463, 219), (463, 419), adduct="[M−H]−")
        self.assertEqual([item["cas"] for item in result["candidates"]], ["375-95-1"])
        matches = result["candidates"][0]["evidence"][0]["matches"]
        self.assertEqual([m["record_ids"] for m in matches], [["LCM-V3-0000048"], ["LCM-V3-0000049"]])
        single = methods.screen_methods("lc-ms1", ions=[195, 196.9, 198.9], polarity="negative", ion_source="ESI")
        self.assertEqual(single["candidate_count"], 5)
        gc = methods.screen_methods("gc-ei", ions=[167, 305, 333, 334])
        self.assertEqual(gc["candidate_count"], 1)
        evidence = gc["candidates"][0]["evidence"]
        self.assertEqual([e["ion_source"] for e in evidence], ["Electron Ionization"])
