"""SpecDetective tool loop and the C1 no-tool comparator."""
from __future__ import annotations

import json
import time
from typing import Optional

from src.agent.evidence import check_evidence
from src.utils.routing import validate_hrms_peak
from src.agent.llm_client import DualAPIClient, message_to_history_dict
from src.agent.prompts import C1_PURE_LLM_SYSTEM_PROMPT, build_agent_system_prompt, format_unknown_peak_message
from src.agent.submission import AgentAnswer, C1Answer, audit_candidates, json_object
from src.config import AGENT_MAX_STEPS
from src.records import error_label, failed_record, peak_metadata
from src.tools.pubchemlite_db import PubChemLiteDB
from src.tools.spectral_tool import SpectralAnalogSearcher
from src.tools.toolbox import SUBMIT_TOOL_SCHEMA, PeakToolbox
from src.utils.chemistry import detect_spectral_cues, extract_inchikey14, ppm_error, precursor_to_neutral_mass


def _unknown_message(peak: dict) -> str:
    # An explicit allowlist keeps filenames, truth, sample order and split labels local.
    public = {k: peak[k] for k in ("precursor_mz", "adduct", "ion_mode", "peaks",
                                    "instrument_type", "collision_energy") if k in peak}
    cues = detect_spectral_cues(float(public["precursor_mz"]), public["adduct"], public["peaks"])
    return format_unknown_peak_message(public, cues)


class _Run:
    def __init__(self, peak: dict, mode: str, client: DualAPIClient):
        self.peak, self.mode, self.client = peak, mode, client
        self.started = time.perf_counter()
        self.turns = []
        self.submissions = []
        self.tool_trace = []
        self.audit = None

    def request(self, messages: list, tools=None):
        turn = {"turn": len(self.turns) + 1, "finish_reason": None}
        self.turns.append(turn)
        resp, usage = self.client.chat_completion(messages=messages, tools=tools,
                                                  tool_choice="auto" if tools else None)
        turn.update(usage)
        choice = resp.choices[0]
        finish = choice.finish_reason
        turn.update(finish_reason=finish, model=getattr(resp, "model", None))
        if finish not in ("stop", "tool_calls"):
            # Incomplete calls must never be parsed, executed, or added to history.
            raise ValueError(f"Unfinished response: finish_reason={finish}")
        return choice.message

    def finish(self, prediction=None, *, error=None):
        if error is None:
            result = {**peak_metadata(self.peak, self.mode), "status": "completed",
                      "prediction": {**prediction, "structure_abstained": not prediction["top5_candidates"]}}
        else:
            result = failed_record(self.peak, self.mode, error_label(error))
        cfg = self.client.config
        result["telemetry"] = {
            "provider": cfg.provider, "model": cfg.model, "thinking": "enabled",
            "reasoning_effort": cfg.reasoning_effort, "max_tokens": cfg.max_tokens,
            "tool_calls": len(self.tool_trace), "api_calls": len(self.turns), "turns": self.turns,
            **{k: sum(t.get(k, 0) for t in self.turns) for k in
               ("prompt_tokens", "completion_tokens", "total_tokens")},
            "elapsed_sec": round(time.perf_counter() - self.started, 3),
            "error": result.get("telemetry", {}).get("error"),
        }
        result.update(tool_trace=self.tool_trace, submission_attempts=self.submissions,
                      hallucination_audit=self.audit)
        return result


def _audit_hallucinations(submission: dict, toolbox: PeakToolbox) -> dict:
    return audit_candidates(submission, toolbox.candidate_catalog)


def _agent_prediction(raw: dict, toolbox: PeakToolbox, run: _Run) -> dict:
    audit = _audit_hallucinations(raw, toolbox)
    candidates = audit.pop("normalized_top5")
    run.audit = {**audit, "seen_candidate_pool_size": len(toolbox.seen_inchikey14s)}
    if audit["has_hallucination"]:
        raise ValueError("Unseen CID or conflicting identity")
    if audit["duplicates"]:
        raise ValueError("Repeated connectivity in ranked candidates")
    answer = AgentAnswer.model_validate(raw)
    if not any(t["tool"] in ("run_metfrag_scoring", "search_pubchemlite_candidates")
               for t in toolbox.tool_trace):
        raise ValueError("At least one candidate search is required")
    if candidates and answer.predicted_formula != candidates[0]["formula"]:
        raise ValueError("Predicted formula does not match the first CID")
    evidence = check_evidence(answer, candidates, toolbox.tool_trace)
    payload = answer.model_dump()
    # Algorithmic exclusivity alone cannot validate a diagnostic structural claim.
    if answer.schymanski_level == "Level 2b":
        evidence.update(proposed_level="Level 2b", review_required=True,
                        review_reason="诊断特异性未经人工复核，仅保留为暂定候选。")
        payload.update(schymanski_level="Level 3", diagnostic_peak_ids=[])
    elif answer.schymanski_level == "Level 3" and not evidence.get("matched_peak_count"):
        evidence.update(review_required=True, review_reason="首选缺乏可核对的碎片匹配，需复核。")
    return {**payload, "top5_candidates": candidates, "evidence_audit": evidence}


def run_spec_detective(
    peak_record: dict, llm_client: DualAPIClient, db: PubChemLiteDB,
    analog_searcher: Optional[SpectralAnalogSearcher] = None, enable_analog: bool = True,
    enable_knowledge: bool = True, max_steps: int = AGENT_MAX_STEPS, mode_name: str = "A1",
) -> dict:
    run = _Run(peak_record, mode_name, llm_client)
    try:
        validate_hrms_peak(peak_record)
        enable_analog = enable_analog and analog_searcher is not None
        toolbox = PeakToolbox(peak_record, db, analog_searcher, enable_analog, enable_knowledge)
        run.tool_trace = toolbox.tool_trace
        tools = toolbox.get_openai_tools()
        messages = [
            {"role": "system", "content": build_agent_system_prompt(enable_analog, enable_knowledge,
                                                                     toolbox.enable_methods)},
            {"role": "user", "content": _unknown_message(peak_record)},
        ]
        for step in range(max_steps):
            final = step == max_steps - 1
            if final:
                messages.append({"role": "user", "content": "Submit the final identification now, using only collected evidence."})
            msg = run.request(messages, [SUBMIT_TOOL_SCHEMA] if final else tools)
            # DeepSeek requires the full reasoning field on every assistant turn with tools.
            messages.append(message_to_history_dict(msg))
            calls = getattr(msg, "tool_calls", None) or []
            if not calls:
                messages.append({"role": "user", "content": "Use an available tool. Finish with submit_identification."})
                continue
            if any(tc.function.name == "submit_identification" for tc in calls):
                if len(calls) != 1:
                    raise ValueError("Submission must follow tool results in a separate turn")
                tc = calls[0]
                attempt = {"arguments": tc.function.arguments}
                run.submissions.append(attempt)
                try:
                    raw = json_object(tc.function.arguments)
                    if isinstance(raw.get("top5_candidates"), list):
                        attempt["candidate_count"] = len(raw["top5_candidates"])
                    run.audit = None
                    prediction = _agent_prediction(raw, toolbox, run)
                    attempt["valid"] = True
                    return run.finish(prediction)
                except ValueError as exc:
                    attempt.update(valid=False, error=error_label(exc))
                    if run.audit:
                        attempt["violations"] = run.audit["hallucinated_items"]
                        attempt["duplicates"] = run.audit["duplicates"]
                    if final or len(run.submissions) >= 2:
                        raise
                    # Only one schema correction. Never return any truth data to the model.
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps({
                        "error": "Invalid submission. Use only observed candidate IDs, no duplicates or extra fields. "
                                 "Check required fields, level, formula and candidate list.",
                        "detail": str(exc)[:300],
                    })})
                    continue
            for tc in calls:
                args = json_object(tc.function.arguments)
                output = toolbox.execute(tc.function.name, args)
                if output.get("error") or str(output.get("engine_status", "")).startswith("msbuddy_error"):
                    raise RuntimeError(output.get("error") or output["engine_status"])
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(output, ensure_ascii=False, allow_nan=False)})
        raise ValueError("No valid submission within the step limit")
    except Exception as exc:
        return run.finish(error=exc)


def _resolve_guess(cand, target_mass: float, pool: dict, names: dict) -> dict:
    """Chemical validity for C1 is separate from agent candidate provenance."""
    from rdkit import Chem, rdBase
    from rdkit.Chem import Descriptors
    from rdkit.Chem.inchi import MolToInchiKey

    key = extract_inchikey14(cand.inchikey14)
    valid = False
    consistent = False
    conflict = False
    if cand.smiles:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(cand.smiles)
            if mol is not None:
                valid = True
                computed = extract_inchikey14(MolToInchiKey(mol))
                conflict = bool(key and key != computed)
                key = computed
                consistent = abs(ppm_error(target_mass, Descriptors.ExactMolWt(mol))) <= 15.0
    elif not key:
        key = names.get(cand.name.lower(), "")
    in_window = bool(key and key in pool)
    # Invalid supplied structures cannot be rescued by an unrelated ID or name.
    supported = (valid and consistent and bool(key) and not conflict) if cand.smiles else in_window
    return {
        **cand.model_dump(), "identifier": "", "inchikey14": key,
        "valid_smiles": valid, "mass_consistent_15ppm": consistent if cand.smiles else None,
        "in_mass_matched_pubchemlite": in_window, "identity_conflict": conflict,
        "chemically_supported": supported,
    }


def run_c1_pure_llm(peak_record: dict, llm_client: DualAPIClient, db: PubChemLiteDB) -> dict:
    run = _Run(peak_record, "C1", llm_client)
    try:
        validate_hrms_peak(peak_record)
        messages = [
            {"role": "system", "content": C1_PURE_LLM_SYSTEM_PROMPT},
            {"role": "user", "content": _unknown_message(peak_record).rsplit("\n", 1)[0]
             + "\nReturn only the requested JSON object."},
        ]
        msg = run.request(messages)
        run.submissions.append({"arguments": msg.content})
        answer = C1Answer.model_validate(json_object(msg.content))
        target = precursor_to_neutral_mass(peak_record["precursor_mz"], peak_record["adduct"])
        rows = db.search_candidates(neutral_mass=target, ppm=15.0, max_candidates=500)
        pool = {r["FirstBlock"]: r for r in rows}
        names = {r["CompoundName"].lower(): r["FirstBlock"] for r in rows if r.get("CompoundName")}
        guesses = [_resolve_guess(g, target, pool, names) for g in answer.top5_candidates]
        keys = [g["inchikey14"] for g in guesses if g["inchikey14"]]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate C1 candidate connectivity")
        run.submissions[-1]["valid"] = True
        return run.finish({**answer.model_dump(), "top5_candidates": guesses})
    except Exception as exc:
        return run.finish(error=exc)
