"""Unified Toolbox: OpenAI Function Calling schemas, tool dispatcher, and anti-hallucination candidate registry."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set

from src.config import DEFAULT_MASS_TOL_PPM, METFRAG_TOP_K_FOR_AGENT
from src.tools.formula_tool import infer_molecular_formulas
from src.tools import method_library
from src.tools.metfrag_tool import format_metfrag_for_agent, run_metfrag_scoring
from src.tools.pubchemlite_db import PubChemLiteDB
from src.tools.spectral_tool import SpectralAnalogSearcher


SUBMIT_TOOL_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_identification",
        "description": (
            "Submit the final non-target screening identification result in strict JSON structure. "
            "MUST be called as the final step once sufficient evidence has been gathered. "
            "Every candidate in top5_candidates MUST come strictly from candidates returned by tools "
            "(never invent structures). For Level 4 or Level 5 unknowns where no candidate is supported, "
            "top5_candidates must be empty."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "schymanski_level": {
                    "type": "string",
                    "enum": ["Level 2b", "Level 3", "Level 4", "Level 5"],
                    "description": (
                        "Schymanski (2014) confidence level for blind screening (no reference standard, "
                        "no exact library hit): Level 2b (diagnostic high-confidence probable structure), "
                        "Level 3 (tentative candidates / indistinguishable isomers), "
                        "Level 4 (unequivocal molecular formula only), "
                        "Level 5 (exact mass only)."
                    ),
                },
                "predicted_formula": {
                    "type": "string",
                    "description": "Most probable neutral molecular formula (empty string if Level 5).",
                },
                "top5_candidates": {
                    "type": "array",
                    "maxItems": 5,
                    "description": (
                        "Ranked Top-1 to Top-5 candidates chosen ONLY from tool-returned candidates. "
                        "Leave empty [] if Level 4/5 with no valid structural candidate."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "identifier": {"type": "string", "description": "Exact CID returned by candidate search or MetFrag."},
                            "rationale": {"type": "string", "description": "Brief supporting evidence."},
                        },
                        "additionalProperties": False,
                        "required": ["identifier", "rationale"],
                    },
                },
                "diagnostic_peak_ids": {
                    "type": "array", "maxItems": 8,
                    "items": {"type": "string"},
                    "description": "For Level 2b cite observed p IDs exclusive to the first CID in the unfiltered MetFrag comparison. Otherwise omit.",
                },
                "evidence_chain": {
                    "type": "array",
                    "description": "Ordered concise summary of key evidence gathered from each tool called.",
                    "items": {"type": "string"},
                },
                "reasoning": {
                    "type": "string",
                    "description": (
                        "Clear analytical chemistry explanation justifying the Top-1 choice (or why isomers "
                        "cannot be distinguished / why the compound is rejected as Level 4/5)."
                    ),
                },
            },
            "required": ["schymanski_level", "predicted_formula", "top5_candidates", "evidence_chain", "reasoning"],
        },
    },
}


class PeakToolbox:
    """
    Per-peak tool execution session.
    Binds the unknown spectrum (m/z, adduct, MS/MS peaks) so the LLM only supplies tool parameters
    rather than retyping large peak tables, and tracks all seen candidate IDs/InChIKey-14s for
    strict hallucination auditing.
    """

    def __init__(
        self,
        peak_record: Dict[str, Any],
        db: PubChemLiteDB,
        analog_searcher: Optional[SpectralAnalogSearcher] = None,
        enable_analog: bool = True,
        enable_knowledge: bool = True,
    ) -> None:
        self.peak = peak_record
        self.db = db
        self.analog_searcher = analog_searcher
        self.enable_analog = enable_analog
        self.enable_knowledge = enable_knowledge
        self.enable_methods = enable_knowledge and method_library.installed()

        self.seen_identifiers: Set[str] = set()
        self.seen_inchikey14s: Set[str] = set()
        self.candidate_catalog: Dict[str, Dict[str, Any]] = {}
        self.tool_trace: List[Dict[str, Any]] = []

    def _register_candidates(self, rows: List[Dict[str, Any]]) -> None:
        for r in rows:
            cid = str(r.get("identifier") or r.get("Identifier") or "").strip()
            ik14 = str(r.get("inchikey14") or r.get("FirstBlock") or "").strip().upper()
            if cid and ik14:
                if cid in self.candidate_catalog and self.candidate_catalog[cid]["inchikey14"] != ik14:
                    raise ValueError("Conflicting catalog identifiers")
                self.seen_identifiers.add(cid)
                self.candidate_catalog[cid] = {
                    "identifier": cid,
                    "inchikey14": ik14,
                    "inchikey": r.get("inchikey") or r.get("InChIKey") or "",
                    "smiles": r.get("smiles") or r.get("SMILES") or "",
                    "name": r.get("name") or r.get("CompoundName") or "",
                    "formula": r.get("formula") or r.get("MolecularFormula") or "",
                }
            if ik14:
                self.seen_inchikey14s.add(ik14)

    def get_openai_tools(self) -> List[Dict[str, Any]]:
        """Build OpenAI Function Calling tool schemas active for the current configuration/ablation."""
        tools: List[Dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": "infer_molecular_formulas",
                    "description": (
                        "Tool 1: Infer probable neutral molecular formulas from the unknown precursor m/z "
                        "and MS/MS fragments using msbuddy (halogen=True enabled) and cross-check formulas "
                        "present in PubChemLite."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ppm": {
                                "type": "number",
                                "description": "Precursor mass tolerance in ppm (default 10.0).",
                                "default": 10.0,
                            },
                            "top_k": {
                                "type": "integer",
                                "description": "Number of top formulas to return (default 5).",
                                "default": 5,
                            },
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_pubchemlite_candidates",
                    "description": (
                        "Tool 2: Search offline PubChemLite exposomics database by exact neutral mass window "
                        "(±ppm) or by a specific molecular formula. Returns candidate count and summary list."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ppm": {
                                "type": "number",
                                "description": "Mass tolerance in ppm (default 5.0; widen to 10.0 only if 0 hits).",
                                "default": 5.0,
                            },
                            "formula": {
                                "type": "string",
                                "description": "Optional neutral molecular formula filter (e.g., 'C8H14ClN5'). Leave empty to search by mass window.",
                            },
                            "limit": {
                                "type": "integer",
                                "description": "Max candidate summaries to return (default 20, max 30).",
                                "default": 20,
                            },
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_metfrag_scoring",
                    "description": (
                        "Tool 3: Run MetFrag in silico MS/MS fragmentation scoring on PubChemLite candidates "
                        "matching the precursor mass window (or optional formula). Returns Top-20 unique "
                        "candidates with observed peak IDs, relative support and differences within the returned set."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ppm": {
                                "type": "number",
                                "description": "Precursor mass window in ppm (default 5.0).",
                                "default": 5.0,
                            },
                            "formula": {
                                "type": "string",
                                "description": "Optional molecular formula filter. Leave empty to score all ±ppm candidates.",
                            },
                            "top_k": {
                                "type": "integer",
                                "description": "Max top candidates to return (default 20).",
                                "default": 20,
                            },
                        },
                    },
                },
            },
        ]

        if self.enable_analog and self.analog_searcher is not None:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "search_spectral_analogs",
                        "description": (
                            "Tool 4: Search reference MassBank MS/MS library (same adduct) using "
                            "ModifiedCosine and CosineGreedy to discover structural analogs, homologs, or "
                            "transformation products with their SMILES scaffold and exact precursor Δm/z."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "top_k": {
                                    "type": "integer",
                                    "description": "Number of top distinct analogs to return (default 5).",
                                    "default": 5,
                                },
                                "max_delta_mz": {
                                    "type": "number",
                                    "description": "Max |Δm/z| window in Da (default 150.0).",
                                    "default": 150.0,
                                },
                            },
                        },
                    },
                }
            )

        if self.enable_knowledge:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "get_exposure_knowledge",
                        "description": (
                            "Tool 5: Retrieve environmental exposomics knowledge from PubChemLite for specific "
                            "candidate Identifiers (PubChem CIDs): agrochemical/pesticide, pharmaceutical, "
                            "OECD PFAS flag, NORMAN Suspect List count, PubMed & patent counts, XLogP, halogens."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "identifiers": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "List of candidate Identifier strings (up to 20 CIDs) from Tools 2 or 3.",
                                }
                            },
                            "required": ["identifiers"],
                        },
                    },
                }
            )

        if self.enable_methods:
            tools.append({"type": "function", "function": {
                "name": "lookup_pollutant_methods",
                "description": "Read cited LC/GC method records for up to five already returned CIDs. "
                               "Exact full-key links only. Not measured spectra or proof of identity.",
                "parameters": {"type": "object", "additionalProperties": False,
                               "properties": {"identifiers": {"type": "array", "minItems": 1, "maxItems": 5,
                                               "uniqueItems": True, "items": {"type": "string"}}},
                               "required": ["identifiers"]}}})
        tools.append(SUBMIT_TOOL_SCHEMA)
        return tools

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch a tool call by name and record audit trace + seen candidates."""
        precursor_mz = float(self.peak["precursor_mz"])
        adduct = str(self.peak["adduct"])
        peaks = self.peak["peaks"]

        for arg in ("ppm", "max_delta_mz", "top_k", "limit"):
            if arg in arguments:
                value = arguments[arg]
                if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{arg} must be positive and finite")
                if arg in ("top_k", "limit") and type(value) is not int:
                    raise ValueError(f"{arg} must be an integer")
        if arguments.get("ppm", 5.0) > 10:
            raise ValueError("Precursor window may not exceed 10 ppm in the agent protocol")

        if tool_name == "infer_molecular_formulas":
            ppm = float(arguments.get("ppm", 10.0))
            top_k = min(int(arguments.get("top_k", 5)), 10)
            res = infer_molecular_formulas(
                precursor_mz=precursor_mz,
                adduct=adduct,
                peaks=peaks,
                ppm=ppm,
                top_k=top_k,
                pubchemlite_db=self.db,
            )

        elif tool_name == "search_pubchemlite_candidates":
            ppm = float(arguments.get("ppm", DEFAULT_MASS_TOL_PPM))
            formula = (arguments.get("formula") or "").strip() or None
            limit = min(int(arguments.get("limit", 20)), 30)
            rows = self.db.search_by_precursor(
                precursor_mz=precursor_mz,
                adduct=adduct,
                ppm=ppm,
                formula=formula,
                max_candidates=501,
            )
            # Report clipping rather than treating the query limit as a total.
            seen_fb: Set[str] = set()
            summary: List[Dict[str, Any]] = []
            for r in rows[:500]:
                fb = r["FirstBlock"]
                if fb in seen_fb:
                    continue
                seen_fb.add(fb)
                summary.append(
                    {
                        "identifier": r["Identifier"],
                        "inchikey14": fb,
                        "inchikey": r.get("InChIKey", ""),
                        "name": r["CompoundName"],
                        "formula": r["MolecularFormula"],
                        "smiles": r["SMILES"],
                        "mass_error_ppm": r.get("mass_error_ppm"),
                    }
                )
                if len(summary) >= limit:
                    break
            self._register_candidates(summary)
            res = {
                "tool": "search_pubchemlite_candidates",
                "ppm": ppm,
                "formula_filter": formula,
                "total_matching_rows": min(len(rows), 500),
                "matching_rows_truncated": len(rows) > 500,
                "returned_unique_candidates": len(summary),
                "candidates": summary,
            }

        elif tool_name == "run_metfrag_scoring":
            ppm = float(arguments.get("ppm", DEFAULT_MASS_TOL_PPM))
            formula = (arguments.get("formula") or "").strip() or None
            top_k = min(int(arguments.get("top_k", METFRAG_TOP_K_FOR_AGENT)), 25)
            raw = run_metfrag_scoring(
                db=self.db,
                precursor_mz=precursor_mz,
                adduct=adduct,
                peaks=peaks,
                ppm=ppm,
                formula=formula,
            )
            res = format_metfrag_for_agent(raw, top_k=top_k, include_exposure_summary=False)
            self._register_candidates(res.get("top_candidates", []))

        elif tool_name == "search_spectral_analogs":
            if not self.enable_analog or self.analog_searcher is None:
                res = {"error": "search_spectral_analogs is disabled in this ablation setting."}
            else:
                top_k = min(int(arguments.get("top_k", 5)), 10)
                max_delta = float(arguments.get("max_delta_mz", 150.0))
                res = self.analog_searcher.search_analogs(
                    precursor_mz=precursor_mz,
                    adduct=adduct,
                    peaks=peaks,
                    top_k=top_k,
                    max_delta_mz=max_delta,
                )

        elif tool_name == "lookup_pollutant_methods":
            if not self.enable_methods:
                res = {"error": "Method library is disabled or unavailable."}
            else:
                ids = arguments.get("identifiers")
                if (set(arguments) != {"identifiers"} or not isinstance(ids, list) or not 1 <= len(ids) <= 5
                        or not all(isinstance(cid, str) and cid in self.candidate_catalog for cid in ids)
                        or len(set(ids)) != len(ids)):
                    raise ValueError("Use 1–5 distinct candidate CIDs returned by the search tools.")
                res = method_library.lookup_candidates([self.candidate_catalog[i] for i in ids], self.peak, limit=3)
                for item in res["results"]:
                    item["records"] = [{k: r[k] for k in (
                        "record_id", "platform", "mode", "level", "selected", "characteristic",
                        "source", "adduct", "ce", "rt", "context", "source_key", "quality", "granularity"
                    )} for r in item["records"]]
        elif tool_name == "get_exposure_knowledge":
            if not self.enable_knowledge:
                res = {"error": "get_exposure_knowledge is disabled in this ablation setting."}
            else:
                raw_ids = arguments.get("identifiers", [])
                if isinstance(raw_ids, str):
                    raw_ids = [raw_ids]
                ids = [str(x).strip() for x in raw_ids[:20]]
                if not ids or not set(ids).issubset(self.seen_identifiers):
                    raise ValueError("Knowledge requests require previously returned candidate CIDs")
                rows = self.db.get_by_identifiers(ids)
                knowledge = [PubChemLiteDB.format_knowledge_record(r) for r in rows]
                res = {
                    "tool": "get_exposure_knowledge",
                    "requested": len(ids),
                    "found": len(knowledge),
                    "records": knowledge,
                }

        else:
            res = {"error": f"Unknown tool: {tool_name}"}

        self.tool_trace.append(
            {
                "tool": tool_name,
                "arguments": arguments,
                "result_summary": _summarize_for_trace(tool_name, res),
                "result": res,
            }
        )
        return res


def _summarize_for_trace(tool_name: str, res: Dict[str, Any]) -> Dict[str, Any]:
    """Keep compact audit info in tool_trace while full payload is preserved in messages."""
    if tool_name == "infer_molecular_formulas":
        return {
            "status": res.get("engine_status"),
            "top_formulas": [x.get("formula") for x in res.get("msbuddy_top_formulas", [])[:3]],
        }
    if tool_name == "search_pubchemlite_candidates":
        return {
            "total_matching_rows": res.get("total_matching_rows"),
            "returned": res.get("returned_unique_candidates"),
        }
    if tool_name == "run_metfrag_scoring":
        return {
            "status": res.get("status"),
            "total_scored": res.get("total_candidates_scored"),
            "top3": [
                {"id": c["identifier"], "name": c["name"], "frag": c["fragmenter_score"], "expl": c["explained_peaks"]}
                for c in res.get("top_candidates", [])[:3]
            ],
        }
    if tool_name == "search_spectral_analogs":
        return {
            "scanned": res.get("scanned_reference_spectra"),
            "top3": [
                {"name": a["ref_name"], "mod_cos": a["modified_cosine"], "delta_mz": a["delta_mz_da"]}
                for a in res.get("analogs", [])[:3]
            ],
        }
    if tool_name == "get_exposure_knowledge":
        return {"found": res.get("found")}
    if tool_name == "lookup_pollutant_methods":
        return {"linked": sum(r["status"] == "linked" for r in res.get("results", []))}
    return {"keys": list(res.keys())}
