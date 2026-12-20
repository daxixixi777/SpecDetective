"""No network, no benchmark modifications. Tests cover both API guards and CLI dispatch."""
from __future__ import annotations

import contextlib
import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.utils.msp_parser import iter_massbank_nist_msp
from src.utils.routing import parse_peak_lines, validate_hrms_peak


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "scripts/07_demo_single_peak.py"
PEAK = dict(precursor_mz=462.9632, adduct="[M-H]-", ion_mode="NEGATIVE",
            peaks=[[218.9862, 24.1], [418.9737, 1000.]])


class RouteTests(unittest.TestCase):
    def test_hrms_accepts_legacy_and_gc_apci_but_not_ei_or_monitoring(self):
        validate_hrms_peak(PEAK)
        validate_hrms_peak(dict(PEAK, instrument_type="GC-APCI-QTOF"))
        for change in (
            {"instrument_type": "GC-EI-TOF"}, {"ion_source": "Electron ionization"},
            {"acquisition_mode": "MRM"}, {"MS Level": "MS1"}, {"route": "lc-ms1"},
            {"transitions": [[463, 219]]}, {"adduct": ""}, {"ion_mode": "POSITIVE"},
            {"charge": -2}, {"precursor_mz": float("nan")}, {"peaks": [[200., float("inf")]]},
            {"peaks": [[200., True]]}, {"peaks": [[463, 219], [463, 419]]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_hrms_peak(dict(PEAK, **change))

    def test_fragment_parser_rejects_mislabelled_or_damaged_tables(self):
        self.assertEqual(parse_peak_lines(["m/z,intensity", "98.9,24"], 463.), [[98.9, 1000.]])
        for bad in ("Q1,Q3", "# Q1 Q3", "98.9,-1", "101,,5", "100 0.5 0.3", "nan 3", "91 inf"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_peak_lines([bad, "110 10"], 463.)

    def test_missing_msp_precursor_type_is_not_imputed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ei.msp"
            path.write_text("Name: EI\nInstrument_type: GC-EI-TOF\nIon_mode: POSITIVE\n"
                            "Spectrum_type: MS\nNum Peaks: 1\n149 555\n", encoding="utf-8")
            record, = iter_massbank_nist_msp(path)
            self.assertEqual(record["adduct"], "")
            self.assertEqual(record["peaks"], [(149., 555.)])


class CliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = staticmethod(runpy.run_path(str(DEMO))["main"])

    def run_cli(self, *argv):
        stream = io.StringIO()
        with patch.object(sys, "argv", [str(DEMO), *argv]), \
             patch.dict(sys.modules, {"src.agent.llm_client": None}), \
             contextlib.redirect_stdout(stream), contextlib.redirect_stderr(io.StringIO()):
            self.main()
        return json.loads(stream.getvalue())

    def test_incomplete_input_does_not_run_default_benchmark(self):
        for argv in ([], ["--mz", "463"], ["--index", "0", "--adduct", "[M-H]-"],
                     ["--peaks-file", str(ROOT / "example_unknown_peak.txt"), "--mz", "462.9632"],
                     ["--route", "hrms-ms1", "--index", "0"], ["--transition", "463", "219"],
                     ["--route", "gc-ei", "--mz", "463"], ["--route", "hrms-ms1", "--mz", "nan", "--adduct", "[M-H]-"]):
            with self.subTest(argv=argv), self.assertRaises(SystemExit) as error:
                self.run_cli(*argv)
            self.assertEqual(error.exception.code, 2)

    def test_each_offline_route_dispatches_without_model_imports(self):
        methods = Mock(return_value={"status": "matches"})
        ms1 = Mock(return_value={"status": "mass_candidates"})
        hrms = Mock(return_value={"status": "tentative_candidates"})
        with patch.dict(sys.modules, {
            "src.tools.method_screen": SimpleNamespace(screen_methods=methods),
            "src.tools.offline_screen": SimpleNamespace(screen_hrms=hrms, screen_exact_mass=ms1),
            "src.tools.pubchemlite_db": SimpleNamespace(PubChemLiteDB=Mock())
        }):
            response = self.run_cli("--route", "lc-mrm", "--ion-source", "esi", "--polarity", "negative",
                                    "--transition", "463", "219", "--transition", "463", "419")
            self.assertEqual(response["status"], "matches")
            self.assertEqual(methods.call_args.kwargs["transitions"], [[463., 219.], [463., 419.]])
            self.run_cli("--route", "gc-ei", "--ions", "149", "167")
            self.assertEqual(methods.call_args.kwargs["ions"], [149., 167.])
            self.run_cli("--route", "hrms-ms1", "--adduct", "[M-H]-", "--mz", "462.9632")
            self.assertEqual(ms1.call_args.args[:2], (462.9632, "[M-H]-"))
            self.run_cli("--offline", "--adduct", "[M-H]-", "--mz", "462.9632",
                         "--peaks-file", str(ROOT / "example_unknown_peak.txt"))
            self.assertEqual(hrms.call_args.args[0]["ion_mode"], "NEGATIVE")
            self.assertEqual(hrms.call_count, 1)
