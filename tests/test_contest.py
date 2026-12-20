"""Local integration tests for the competition workbench. No provider calls."""
import importlib
import json
import threading
import tempfile
import os
from pathlib import Path
import unittest
from http.client import HTTPConnection
from unittest.mock import Mock, patch

from src import contest
from src.agent.prompts import build_agent_system_prompt
from src.tools import method_library as library
from src.tools.pubchemlite_db import PubChemLiteDB
from src.tools.toolbox import PeakToolbox
from src.utils.artifacts import atomic_write

app = importlib.import_module("scripts.09_contest_app")
PEAK = contest.peak_from_input(contest.DEFAULT_INPUT)
KEY = "UZUFPBIDKMEQEQ-UHFFFAOYSA-N"


@unittest.skipUnless(library.installed(), "Optional LC/GC metadata is absent")
class MethodTests(unittest.TestCase):
    def test_full_key_required_and_no_score_change(self):
        candidate = {"identifier": "67821", "inchikey": KEY, "rank": 1, "c3_score": 0.5}
        bad = {**candidate, "identifier": "wrong", "inchikey": KEY[:14]+"-ZZZZZZZZZZ-N"}
        package = library.attach_methods({"candidates": [candidate, bad]}, PEAK)
        self.assertEqual([c["identifier"] for c in package["candidates"]], ["67821", "wrong"])
        self.assertEqual(candidate["c3_score"], 0.5)
        self.assertEqual(bad["methods"]["status"], "no_record")
        records = candidate["methods"]["records"]
        self.assertEqual([(r["selected"],r["characteristic"],r["ce"]) for r in records[:2]],
                         [("463","219","12 eV"), ("463","419","15 eV")])
        self.assertEqual(records[0]["source_key"], "10.1007/s00216-025-05886-0")
        self.assertTrue(all(r["inchikey"] == KEY for r in records))
        mismatch = library.lookup_candidates([candidate], {"instrument_type": "GC-APCI-QTOF"})
        self.assertIn("平台", mismatch["results"][0]["records"][0]["context"])

    def test_search_and_platform(self):
        for term in ("375-95-1", "pfna", KEY.lower()):
            res = library.search_library(term, "LC")
            self.assertEqual(res["candidates"][0]["inchikey"], KEY)
            self.assertTrue(all(r["platform"]=="LC" for r in res["candidates"][0]["methods"]["records"]))
        self.assertEqual(library.search_library(KEY, "GC")["status"], "no_match")
        with self.assertRaises(ValueError):
            library.search_library("")

    def test_tool_whitelist_and_ablation(self):
        tb = PeakToolbox(PEAK, PubChemLiteDB())
        name = "lookup_pollutant_methods"
        ids = {"identifiers": ["67821"]}
        with self.assertRaises(ValueError):
            tb.execute(name, ids)
        tb.execute("search_pubchemlite_candidates", {})
        old = tb.candidate_catalog.copy()
        obj = tb.execute(name, ids)
        self.assertEqual(obj["results"][0]["status"], "linked")
        self.assertEqual(tb.candidate_catalog, old)
        self.assertIn(name, json.dumps(tb.get_openai_tools()))
        for wrong in ([], ["67821"]*2, ["67821", "not-returned"]):
            with self.assertRaises(ValueError):
                tb.execute(name, {"identifiers":wrong})
        isolated = PeakToolbox(PEAK, Mock(), enable_knowledge=False)
        self.assertNotIn(name, json.dumps(isolated.get_openai_tools()))
        self.assertNotIn(name, build_agent_system_prompt(True,False,True))
        self.assertIn("error",isolated.execute(name,ids))

    def test_optional_missing_does_not_erase_candidate(self):
        result = {"candidates":[{"identifier":"a","inchikey":KEY}]}
        with patch.object(library,"_index",side_effect=ValueError()):
            self.assertIn("method_warning",library.attach_methods(result))
        self.assertEqual(result["candidates"][0]["identifier"],"a")


class InputTests(unittest.TestCase):
    def test_no_model_calls_without_explicit_confirmation(self):
        with patch.object(contest, "_agent_review", return_value={"kind":"mock"}) as review:
            query = dict(contest.DEFAULT_INPUT, action="online")
            for enabled, confirmed in ((False,True),(True,False),(True,"true")):
                with self.assertRaises(ValueError):
                    contest.analyze(dict(query,confirm=confirmed),enabled)
            with self.assertRaises(ValueError):
                contest.analyze(dict(contest.EXAMPLES["gc-ei"],action="online",confirm=True),True)
            review.assert_not_called()
            self.assertEqual(contest.analyze(dict(query,confirm=True),True)["agent"]["kind"],"mock")
            review.assert_called_once()

    def test_replay_is_only_for_the_specific_spectrum(self):
        query = dict(contest.DEFAULT_INPUT, text="168.9888 1000")
        with patch.object(contest, "_agent_review") as review:
            self.assertIsNone(contest._replay(contest.peak_from_input(query)))
            self.assertIsNone(contest._replay(dict(PEAK,collision_energy="30 eV")))
            review.assert_not_called()

    def test_bad_data_fails_before_backend(self):
        with patch.object(contest,"screen_hrms") as screen:
            for changes in (dict(text="Q1 Q3\n463 219"),dict(text="100 0"),dict(mz="NaN"),
                            dict(instrument="GC-EI"),dict(adduct="")):
                with self.assertRaises(ValueError):
                    contest.analyze(dict(contest.DEFAULT_INPUT,**changes))
            screen.assert_not_called()
        with self.assertRaises(ValueError):
            contest.analyze(dict(contest.EXAMPLES["gc-mrm"],text="149 65 81"))

    def test_online_credential_not_in_config(self):
        fake = Mock(provider="example",model="test",api_key="no-credentials-in-frontend")
        with patch("src.config.load_api_config",return_value=fake), patch.object(library,"stats",return_value={}):
            self.assertNotIn(fake.api_key,json.dumps(contest.config(True)))
            self.assertFalse(contest.config()["online"])


class CheckpointTests(unittest.TestCase):
    def test_temporary_windows_lock_and_permanent_failure(self):
        error = PermissionError("sharing violation")
        error.winerror = 5
        replace = os.replace
        with tempfile.TemporaryDirectory() as folder, patch("src.utils.artifacts.time.sleep") as sleep:
            path = Path(folder) / "snapshot.json"
            path.write_text("first")

            def retry_once(source, dest):
                self.assertEqual(path.read_text(), "first")
                if sleep.call_count == 0:
                    raise error
                replace(source, dest)

            with patch("src.utils.artifacts.os.replace",side_effect=retry_once):
                atomic_write(path, "second")
            self.assertEqual(sleep.call_count, 1)
            with patch("src.utils.artifacts.os.replace",side_effect=error), self.assertRaises(PermissionError):
                atomic_write(path, "third")
            self.assertEqual(path.read_text(),"second")
            self.assertEqual(list(Path(folder).iterdir()),[path])


class LocalServerTests(unittest.TestCase):
    def test_local_session_and_explicit_assets(self):
        with app.LocalServer() as server:
            worker = threading.Thread(target=server.serve_forever,daemon=True)
            worker.start()
            try:
                def request(method,path,headers):
                    conn=HTTPConnection("127.0.0.1",server.server_port,timeout=5)
                    try:
                        conn.request(method,path,body=b'{}' if method=="POST" else None,headers=headers)
                        response=conn.getresponse()
                        return response.status,response.read()
                    finally:
                        conn.close()
                self.assertEqual(request("GET","/.env",{})[0],404)
                self.assertEqual(request("GET","/",{"Host":"invalid.local"})[0],403)
                self.assertIn(server.token.encode(),request("GET","/",{})[1])
                self.assertEqual(request("POST","/api/analyze",{})[0],403)
                hdr={"X-Session":server.token,"Content-Type":"application/json"}
                self.assertEqual(request("POST","/api/analyze",dict(hdr,Origin="https://example.invalid"))[0],403)
                self.assertEqual(request("POST","/api/analyze",hdr)[0],400)
            finally:
                server.shutdown()
                worker.join(timeout=1)
