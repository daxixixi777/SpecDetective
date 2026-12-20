"""Analytical chemistry utilities: adduct math, formula parsing, PFAS & mass-delta cues."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# Neutral loss from 1H + 19F (NIST isotope masses, Da).
HF_NEUTRAL_LOSS_DA = 1.00782503223 + 18.998403163
PROTON_MASS = 1.007276466621
ELECTRON_MASS = 0.000548579909

# Mapping adduct string -> (mass_shift_from_neutral, polarity, metfrag_precursor_ion_mode)
ADDUCT_TABLE: Dict[str, Tuple[float, str, int]] = {
    "[M+H]+": (PROTON_MASS, "POSITIVE", 1),
    "[M-H]-": (-PROTON_MASS, "NEGATIVE", -1),
    "[M+NH4]+": (18.033823, "POSITIVE", 18),
    "[M+Na]+": (22.989218, "POSITIVE", 23),
    "[M+K]+": (38.963158, "POSITIVE", 39),
    "[M]+": (-ELECTRON_MASS, "POSITIVE", 0),
    "[M]-": (ELECTRON_MASS, "NEGATIVE", 0),
    "[M+Cl]-": (34.969402, "NEGATIVE", 35),
    "[M+FA-H]-": (44.998201, "NEGATIVE", 45),
    "[M+HCOO]-": (44.998201, "NEGATIVE", 45),
    "[M+CH3COO]-": (59.013851, "NEGATIVE", 59),
}

# Common chemical transformations for ModifiedCosine Δm/z interpretation (in Da)
COMMON_DELTAS: List[Tuple[float, str]] = [
    (0.0000, "near-isobaric precursors (Δm ≈ 0)"),
    (1.0034, "possible 13C isotope shift"),
    (2.0157, "H2 (hydrogenation / unsaturation)"),
    (12.0000, "C"),
    (14.0157, "CH2 (methylation / homologous series)"),
    (15.9949, "O (hydroxylation / oxidation / N-oxide)"),
    (17.0265, "NH3"),
    (18.0106, "H2O (hydration / dehydration)"),
    (17.9906, "F - H (fluorination)"),
    (26.0157, "C2H2"),
    (27.9949, "CO (formylation / carbonyl)"),
    (28.0313, "C2H4 (ethylation / C2 homolog)"),
    (30.0106, "CH2O (methoxylation - H2 / hydroxymethylation)"),
    (31.9898, "O2 (dihydroxylation)"),
    (33.9610, "Cl - H (chlorination / dechlorination)"),
    (42.0106, "C2H2O (acetylation)"),
    (42.0470, "C3H6 (propylation)"),
    (43.9898, "CO2 (carboxylation / decarboxylation)"),
    (49.9968, "CF2 (PFAS homologous chain extension)"),
    (77.9105, "Br - H (bromination / debromination)"),
    (79.9568, "SO3 (sulfation)"),
    (99.9936, "C2F4 (PFAS C2F4 extension)"),
    (162.0528, "C6H10O5 (hexose / glycosylation)"),
    (176.0321, "C6H8O6 (glucuronidation)"),
]

# Characteristic PFAS fragment ions (negative mode common diagnostics)
PFAS_DIAGNOSTIC_FRAGMENTS: List[Tuple[float, str]] = [
    (68.9958, "CF3-"),
    (79.9574, "SO3-"),
    (98.9558, "FSO3-"),
    (118.9926, "C2F5-"),
    (168.9894, "C3F7-"),
    (218.9862, "C4F9-"),
    (268.9830, "C5F11-"),
    (318.9798, "C6F13-"),
]

_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_PFAS_SMARTS = None


def normalize_adduct(adduct: str, ion_mode: Optional[str] = None) -> str:
    """Normalize adduct strings like '[M+H]+' or 'M+H' into canonical form."""
    if not adduct:
        return ""  # Polarity cannot establish the species or charge of a precursor.
    cleaned = adduct.strip().replace(" ", "").replace("−", "-")
    if cleaned in ADDUCT_TABLE:
        return cleaned
    upper = cleaned.upper()
    if upper in ("M+H", "[M+H]", "[M+H]+", "M+H+"):
        return "[M+H]+"
    if upper in ("M-H", "[M-H]", "[M-H]-", "M-H-"):
        return "[M-H]-"
    if upper in ("M+NA", "[M+NA]+", "[M+NA]"):
        return "[M+Na]+"
    if upper in ("M+NH4", "[M+NH4]+", "[M+NH4]"):
        return "[M+NH4]+"
    if upper in ("M+K", "[M+K]+"):
        return "[M+K]+"
    if upper in ("M+FA-H", "[M+FA-H]-", "[M+HCOO]-"):
        return "[M+FA-H]-"
    if upper in ("M+CL", "[M+CL]-"):
        return "[M+Cl]-"
    return cleaned


def precursor_to_neutral_mass(precursor_mz: float, adduct: str) -> float:
    """Convert ionized precursor m/z to neutral monoisotopic mass."""
    norm = normalize_adduct(adduct)
    if norm not in ADDUCT_TABLE:
        raise ValueError(f"Unsupported adduct '{adduct}' (normalized '{norm}')")
    shift, _, _ = ADDUCT_TABLE[norm]
    return float(precursor_mz) - shift


def neutral_to_precursor_mz(neutral_mass: float, adduct: str) -> float:
    """Convert neutral monoisotopic mass to ionized precursor m/z."""
    norm = normalize_adduct(adduct)
    if norm not in ADDUCT_TABLE:
        raise ValueError(f"Unsupported adduct '{adduct}'")
    shift, _, _ = ADDUCT_TABLE[norm]
    return float(neutral_mass) + shift


def get_adduct_info(adduct: str) -> Tuple[float, str, int]:
    """Return (mass_shift, polarity, metfrag_precursor_ion_mode)."""
    norm = normalize_adduct(adduct)
    if norm not in ADDUCT_TABLE:
        raise ValueError(f"Unsupported adduct '{adduct}'")
    return ADDUCT_TABLE[norm]


def ppm_error(observed: float, theoretical: float) -> float:
    """Signed mass error in ppm: (observed - theoretical) / theoretical * 1e6."""
    if theoretical == 0:
        return 0.0
    return (observed - theoretical) / theoretical * 1e6


def mass_window_da(mass: float, ppm: float) -> float:
    """Half-width mass window in Da for a given ppm tolerance."""
    return abs(mass) * ppm * 1e-6


def extract_inchikey14(inchikey: Optional[str]) -> str:
    """Return the 14-character connectivity block of an InChIKey (uppercase)."""
    if not inchikey:
        return ""
    s = str(inchikey).strip().upper()
    if "-" in s:
        s = s.split("-")[0]
    return s[:14] if len(s) >= 14 else ""


def parse_formula(formula: Optional[str]) -> Dict[str, int]:
    """Parse a chemical formula like 'C8H14ClN5' into element counts."""
    counts: Dict[str, int] = {}
    if not formula:
        return counts
    for elem, num in _FORMULA_RE.findall(str(formula).strip()):
        counts[elem] = counts.get(elem, 0) + (int(num) if num else 1)
    return counts


def has_halogens(formula: Optional[str]) -> Dict[str, int]:
    """Return halogen counts (F, Cl, Br, I) present in a formula."""
    counts = parse_formula(formula)
    return {h: counts[h] for h in ("F", "Cl", "Br", "I") if counts.get(h, 0) > 0}


def is_oecd_pfas(smiles: Optional[str] = None, formula: Optional[str] = None) -> Optional[bool]:
    """OECD 2021 §2.3. None means that the structure could not be assessed."""
    global _PFAS_SMARTS
    if not smiles:
        return None
    from rdkit import Chem
    from rdkit.rdBase import BlockLogs

    if _PFAS_SMARTS is None:
        _PFAS_SMARTS = Chem.MolFromSmarts("[CX4;H0;!$(*~[Cl,Br,I])]([F])([F])")
    with BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    return mol.HasSubstructMatch(_PFAS_SMARTS) if mol is not None else None


def explain_mass_delta(delta_mz: float, tol_da: float = 0.015) -> str:
    """Match a precursor Δm/z (query - reference) against common chemical shifts."""
    sign = "+" if delta_mz >= 0 else "-"
    abs_delta = abs(delta_mz)
    best_label = None
    best_err = tol_da
    for shift, desc in COMMON_DELTAS:
        err = abs(abs_delta - shift)
        if err <= best_err:
            best_err = err
            if shift == 0.0:
                best_label = desc
            else:
                best_label = f"{sign}{desc} (err={err:.4f} Da)"
    return best_label or f"unassigned shift ({delta_mz:+.4f} Da)"


def detect_spectral_cues(
    precursor_mz: float,
    adduct: str,
    peaks: List[List[float]],
    tol_da: float = 0.01,
) -> Dict[str, object]:
    """
    Compute lightweight analytical chemistry cues directly from the unknown spectrum:
    - Mass defect (fractional mass & Kendrick CF2 defect)
    - Diagnostic PFAS fragments (in negative mode)
    - Common neutral losses from precursor
    """
    norm_adduct = normalize_adduct(adduct)
    _, polarity, _ = get_adduct_info(norm_adduct)
    mass_defect = precursor_mz - round(precursor_mz)
    # Kendrick mass scaled to CF2 (49.99681 -> 50.0)
    kmd_cf2 = round(precursor_mz * (50.0 / 49.99681)) - precursor_mz * (50.0 / 49.99681)

    max_int = max((p[1] for p in peaks), default=1.0) or 1.0
    norm_peaks = [(float(p[0]), float(p[1]) / max_int * 100.0) for p in peaks]

    pfas_hits = []
    if polarity == "NEGATIVE":
        for target_mz, ion_label in PFAS_DIAGNOSTIC_FRAGMENTS:
            for mz, rel_i in norm_peaks:
                if abs(mz - target_mz) <= tol_da and rel_i >= 2.0:
                    pfas_hits.append({"mz": round(mz, 4), "rel_intensity": round(rel_i, 1), "ion": ion_label})
                    break

    neutral_loss_targets = [
        (18.0106, "H2O"),
        (HF_NEUTRAL_LOSS_DA, "HF"),
        (27.9949, "CO"),
        (35.9767, "HCl"),
        (43.9898, "CO2"),
        (46.0055, "HCOOH"),
        (63.9619, "SO2"),
        (79.9568, "SO3"),
    ]
    nl_hits = []
    for mz, rel_i in sorted(norm_peaks, key=lambda x: x[1], reverse=True)[:15]:
        loss = precursor_mz - mz
        if loss < 15.0:
            continue
        for target_loss, loss_name in neutral_loss_targets:
            if abs(loss - target_loss) <= tol_da:
                nl_hits.append(
                    {"loss_da": round(loss, 4), "formula": loss_name, "frag_mz": round(mz, 4), "rel_intensity": round(rel_i, 1)}
                )
                break

    return {
        "polarity": polarity,
        "mass_defect_da": round(mass_defect, 4),
        "kendrick_mass_defect_cf2": round(kmd_cf2, 4),
        "low_or_negative_mass_defect_hint": mass_defect <= 0.05,
        "pfas_diagnostic_fragments": pfas_hits,
        "notable_neutral_losses": nl_hits[:6],
    }
