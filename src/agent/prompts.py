"""Analytical chemistry system prompts for SpecDetective (A1/A2/A3) and pure LLM baseline (C1)."""

from __future__ import annotations

from typing import Any, Dict, List


def build_agent_system_prompt(enable_analog: bool = True, enable_knowledge: bool = True,
                              enable_methods: bool = False) -> str:
    """Advertise only available evidence sources. A2 and A3 remain isolated."""
    optional = []
    if enable_analog:
        optional.append(
            "If a scaffold or transformation is ambiguous, use search_spectral_analogs. "
            "Check ref_adduct, instrument and energy. Similarity or a mass shift alone cannot identify a structure."
        )
    if enable_knowledge:
        optional.append(
            "For unresolved alternatives you may use get_exposure_knowledge on returned CIDs. "
            "Exposure annotations, PubMed and patent counts are contextual priors only. "
            "They cannot establish sample occurrence or override contradictory fragment evidence."
        )
    if enable_methods and enable_knowledge:
        optional.append(
            "Use lookup_pollutant_methods on shortlisted CIDs for cited method context where useful. "
            "Keep literature ion settings, CE and RT separate from measurements. Never combine rows, "
            "infer fragment intensities, increase confidence from a method hit or penalize missing records. "
            "Cite record_id and context differences when reporting a method."
        )
    return "\n".join([
        "You are SpecDetective, screening environmental pollutants by high-resolution MS/MS. "
        "Interpret only the supplied observation and tool results. Do not propose laboratory work.",
        "Start with run_metfrag_scoring at 5 ppm without a formula filter. If no hits, widen once to 10 ppm. "
        "Use infer_molecular_formulas for competing formulas or when no structure is supported. "
        "MS1 isotope patterns are unavailable. Never force the top formula. "
        "Use search_pubchemlite_candidates if additional mass-compatible candidates are needed.",
        "Compare shared, exclusive and unexplained peaks, their m/z, intensity and explained_intensity_fraction. "
        "A pID links to a measured peak in fragment_comparison. MetFrag assignments are predictions. "
        "Differences are relative to the compared candidates only. Treat unavailable evidence as unknown. "
        "Prefer supported candidates over zero explained peaks; explain any exception. "
        "Check competitors with the same formula. Common losses, mass defect and PFAS cues are not specific.",
        *optional,
        "Only select exact CID strings returned by candidate search or MetFrag. Submit each connectivity once, "
        "best first. Give identifier and rationale only per selection. Use the exact formula of the first CID. "
        "Never infer a particular stereoisomer solely from a database label.",
        "Level 2b requires a chemically diagnostic observation ruling out credible alternatives. "
        "Cite diagnostic_peak_ids such as [\"p3\"] from the first candidate's exclusive_peak_ids. "
        "This requires at least two candidates and a complete MetFrag run at >=5 ppm without formula filtering, "
        "clipping or removed CIDs. Exclusivity alone is insufficient. Otherwise omit diagnostic_peak_ids.",
        "Level 3: plausible but unresolved structures. Levels 2b and 3 require 1 to 5 candidates. "
        "Abstain from structure assignment if no candidate is supported; a mass hit alone is insufficient.",
        "Level 4: no candidates, one unequivocal neutral formula supported by msbuddy fragments within 5 ppm "
        "with no competing formula in that window. Use infer_molecular_formulas with top_k=10 and >=5 ppm, "
        "check alternatives_truncated and pubchemlite_summary_truncated. If unresolved use Level 5.",
        "Level 5: mass only, empty candidate list and empty formula. A missing database hit does not imply absence. "
        "Call submit_identification alone in the last turn with concise evidence and limitations. "
        "Do not provide hidden reasoning.",
    ])


def format_unknown_peak_message(peak_record: Dict[str, Any], spectral_cues: Dict[str, Any]) -> str:
    """Format an unknown feature peak (strictly WITHOUT ground-truth identity) for the agent."""
    peaks: List[List[float]] = peak_record["peaks"]
    # Present top 25 peaks by intensity (sorted by m/z) so the prompt is informative and compact
    top_peaks = sorted(peaks, key=lambda x: x[1], reverse=True)[:25]
    top_peaks.sort(key=lambda x: x[0])
    peak_lines = "\n".join(f"  {mz:.4f}  {inten:.1f}" for mz, inten in top_peaks)

    return (
        f"Identify the following unknown HRMS/MS feature from environmental non-target screening:\n"
        f"- Precursor m/z: {float(peak_record['precursor_mz']):.5f}\n"
        f"- Adduct: {peak_record['adduct']} (Ion mode: {peak_record['ion_mode']})\n"
        f"- Instrument type: {peak_record.get('instrument_type', 'HRMS')}\n"
        f"- Collision energy: {peak_record.get('collision_energy', 'N/A')}\n"
        f"- Total MS/MS peaks: {len(peaks)} (showing top {len(top_peaks)} by intensity, normalized to 1000):\n"
        f"{peak_lines}\n\n"
        f"- Automated spectral cues:\n"
        f"  * Mass defect: {spectral_cues['mass_defect_da']} Da | KMD(CF2): {spectral_cues['kendrick_mass_defect_cf2']}\n"
        f"  * Possible PFAS-related fragments (nonspecific): {spectral_cues['pfas_diagnostic_fragments']}\n"
        f"  * Notable neutral losses: {spectral_cues['notable_neutral_losses']}\n\n"
        "Use your offline analytical tools to gather evidence, then call `submit_identification`."
    )


C1_PURE_LLM_SYSTEM_PROMPT = (
    "You are an analytical chemist identifying an unknown environmental contaminant directly from its "
    "high-resolution MS/MS spectrum (without external databases or tools). "
    "Use Level 2b for diagnostic evidence, Level 3 for tentative candidates. For Level 4 return a unique "
    "formula and no candidates. For Level 5 return an empty formula and no candidates. "
    "For Level 2b/3 give a formula and 1 to 5 unique candidates in rank order, with ranks starting at 1. "
    "Return ONLY a valid JSON object (no markdown fences, no extra prose) with exact keys:\n"
    "{\n"
    '  "schymanski_level": "Level 2b" | "Level 3" | "Level 4" | "Level 5",\n'
    '  "predicted_formula": "molecular formula string",\n'
    '  "top5_candidates": [\n'
    '    {"rank": 1, "name": "...", "formula": "...", "smiles": "...", "inchikey14": "14-char block if known else empty"}\n'
    "  ],\n"
    '  "reasoning": "brief explanation"\n'
    "}"
)
