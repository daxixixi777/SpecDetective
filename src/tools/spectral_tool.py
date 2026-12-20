"""Tool 4: Reference spectral analog search via matchms ModifiedCosine & CosineGreedy."""

from __future__ import annotations

from importlib.metadata import version
from src.utils.artifacts import digest, file_hash, read_cache, write_json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.config import ANALOG_CACHE_DIR, ANALOG_PRECURSOR_DIFF_MAX_DA, MASSBANK_REF_PKL
from src.utils.chemistry import explain_mass_delta, get_adduct_info, normalize_adduct


def _analog_cache_key(
    precursor_mz: float,
    adduct: str,
    peaks: List[List[float]],
    top_k: int,
    max_delta_mz: float,
    fragment_tol_da: float,
    min_matched_peaks: int,
    ref_path: Path,
) -> str:
    return digest({
        "ref": file_hash(ref_path), "code": file_hash(Path(__file__)),
        "chemistry": file_hash(Path(__file__).parents[1] / "utils" / "chemistry.py"),
        "engine": version("matchms"), "mz": float(precursor_mz), "adduct": normalize_adduct(adduct),
        "top_k": top_k, "max_delta": float(max_delta_mz), "peaks": peaks,
        "tol": fragment_tol_da, "min_matches": min_matched_peaks,
    })


class SpectralAnalogSearcher:
    """
    Fast analog searcher over the zero-leakage MassBank reference library.
    Uses same-polarity + sorted precursor m/z binary search (|Δm/z| <= 150 Da)
    before running matchms ModifiedCosine and CosineGreedy.
    """

    def __init__(self, ref_pkl_path: Path = MASSBANK_REF_PKL) -> None:
        self.ref_pkl_path = Path(ref_pkl_path)
        self._loaded = False
        self._by_polarity: Dict[str, Dict[str, Any]] = {}

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if not self.ref_pkl_path.exists():
            raise FileNotFoundError(
                f"Reference spectral cache not found: {self.ref_pkl_path}. "
                "Run scripts/01_build_database_and_benchmark.py first."
            )
        with open(self.ref_pkl_path, "rb") as fh:
            raw_records: List[Dict[str, Any]] = pickle.load(fh)

        from matchms import Spectrum

        grouped: Dict[str, List[Dict[str, Any]]] = {"POSITIVE": [], "NEGATIVE": []}
        for rec in raw_records:
            pol = str(rec.get("ion_mode", "")).upper()
            if pol not in grouped or not rec.get("inchikey14") or not rec.get("adduct"):
                continue
            peaks = rec.get("peaks", [])
            if not peaks:
                continue
            mz_arr = np.array([p[0] for p in peaks], dtype=np.float64)
            int_arr = np.array([p[1] for p in peaks], dtype=np.float64)
            max_i = float(int_arr.max()) if len(int_arr) else 1.0
            if max_i > 0:
                int_arr = int_arr / max_i
            spec = Spectrum(
                mz=mz_arr,
                intensities=int_arr,
                metadata={
                    "precursor_mz": float(rec["precursor_mz"]),
                    "compound_name": rec.get("name", ""),
                    "inchikey": rec.get("inchikey", ""),
                    "smiles": rec.get("smiles", ""),
                    "formula": rec.get("formula", ""),
                    "adduct": rec.get("adduct", ""),
                    "db_id": rec.get("db_id", ""),
                },
            )
            grouped[pol].append(
                {
                    "precursor_mz": float(rec["precursor_mz"]),
                    "db_id": rec.get("db_id", ""),
                    "name": rec.get("name", ""),
                    "inchikey": rec.get("inchikey", ""),
                    "inchikey14": rec.get("inchikey14", ""),
                    "smiles": rec.get("smiles", ""),
                    "formula": rec.get("formula", ""),
                    "adduct": rec.get("adduct", ""),
                    "instrument_type": rec.get("instrument_type", ""),
                    "collision_energy": rec.get("collision_energy", ""),
                    "spectrum": spec,
                }
            )

        for pol, items in grouped.items():
            items.sort(key=lambda x: x["precursor_mz"])
            mzs = np.array([x["precursor_mz"] for x in items], dtype=np.float64)
            self._by_polarity[pol] = {"mzs": mzs, "items": items}

        self._loaded = True

    def search_analogs(
        self,
        precursor_mz: float,
        adduct: str,
        peaks: List[List[float]],
        top_k: int = 5,
        max_delta_mz: float = ANALOG_PRECURSOR_DIFF_MAX_DA,
        fragment_tol_da: float = 0.01,
        min_matched_peaks: int = 2,
        exclude_inchikey14: Optional[str] = None,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """
        Search reference MassBank library for structural analogs using ModifiedCosine and CosineGreedy.
        Deduplicates returned hits by InChIKey-14 so Top-K are distinct chemical analogs.
        """
        if use_cache and not exclude_inchikey14:
            key = _analog_cache_key(precursor_mz, adduct, peaks, top_k, max_delta_mz,
                                    fragment_tol_da, min_matched_peaks, self.ref_pkl_path)
            cache_file = ANALOG_CACHE_DIR / f"{key}.json"
            cached = read_cache(cache_file)
            if cached and "analogs" in cached:
                return cached

        self._ensure_loaded()
        from matchms import Spectrum
        from matchms.similarity import CosineGreedy, ModifiedCosine

        norm_adduct = normalize_adduct(adduct)
        _, polarity, _ = get_adduct_info(norm_adduct)

        bucket = self._by_polarity.get(polarity)
        if not bucket or len(bucket["items"]) == 0:
            return {
                "tool": "search_spectral_analogs",
                "polarity": polarity,
                "scanned_reference_spectra": 0,
                "analogs": [],
            }

        mz_arr = np.array([float(p[0]) for p in peaks], dtype=np.float64)
        int_arr = np.array([float(p[1]) for p in peaks], dtype=np.float64)
        if len(mz_arr) == 0:
            return {"tool": "search_spectral_analogs", "polarity": polarity, "scanned_reference_spectra": 0, "analogs": []}

        order = np.argsort(mz_arr)
        mz_arr = mz_arr[order]
        int_arr = int_arr[order]
        max_i = float(int_arr.max())
        if max_i > 0:
            int_arr = int_arr / max_i

        query_spec = Spectrum(
            mz=mz_arr,
            intensities=int_arr,
            metadata={"precursor_mz": float(precursor_mz)},
        )

        mzs = bucket["mzs"]
        items = bucket["items"]
        lo = int(np.searchsorted(mzs, precursor_mz - max_delta_mz, side="left"))
        hi = int(np.searchsorted(mzs, precursor_mz + max_delta_mz, side="right"))

        mod_cos = ModifiedCosine(tolerance=fragment_tol_da)
        std_cos = CosineGreedy(tolerance=fragment_tol_da)

        # Different ion forms can mimic a chemical mass shift in ModifiedCosine.
        sub_items = [ref for ref in items[lo:hi] if normalize_adduct(ref["adduct"]) == norm_adduct]
        if not sub_items:
            return {
                "tool": "search_spectral_analogs",
                "polarity": polarity,
                "query_precursor_mz": round(float(precursor_mz), 5),
                "max_delta_mz_da": max_delta_mz,
                "scanned_reference_spectra": 0,
                "analogs": [],
            }

        sub_specs = [ref["spectrum"] for ref in sub_items]
        mc_res = mod_cos.matrix(sub_specs, [query_spec])
        mc_scores = mc_res.to_array("score")[:, 0]
        mc_matches_arr = mc_res.to_array("matches")[:, 0]

        best_by_ik14: Dict[str, Dict[str, Any]] = {}
        excl = (exclude_inchikey14 or "").strip().upper()

        hit_indices = np.where((mc_scores >= 0.20) & (mc_matches_arr >= min_matched_peaks))[0]
        for rel_idx in hit_indices:
            ref = sub_items[int(rel_idx)]
            ref_ik14 = ref["inchikey14"]
            if excl and ref_ik14 == excl:
                continue

            mc_score = float(mc_scores[int(rel_idx)])
            mc_matches = int(mc_matches_arr[int(rel_idx)])

            prev = best_by_ik14.get(ref_ik14)
            if prev is None or (mc_score, mc_matches) > (prev["modified_cosine"], prev["modified_matched_peaks"]):
                sc_pair = std_cos.pair(query_spec, ref["spectrum"])
                sc_score = float(sc_pair["score"])
                sc_matches = int(sc_pair["matches"])
                delta_mz = float(precursor_mz) - float(ref["precursor_mz"])
                best_by_ik14[ref_ik14] = {
                    "ref_db_id": ref["db_id"],
                    "ref_name": ref["name"],
                    "ref_adduct": ref["adduct"],
                    "ref_instrument_type": ref["instrument_type"],
                    "ref_collision_energy": ref["collision_energy"],
                    "ref_inchikey14": ref_ik14,
                    "ref_formula": ref["formula"],
                    "ref_smiles": ref["smiles"],
                    "ref_precursor_mz": round(float(ref["precursor_mz"]), 5),
                    "delta_mz_da": round(delta_mz, 4),
                    "delta_mz_interpretation": explain_mass_delta(delta_mz),
                    "modified_cosine": round(mc_score, 4),
                    "modified_matched_peaks": mc_matches,
                    "direct_cosine": round(sc_score, 4),
                    "direct_matched_peaks": sc_matches,
                }

        ranked = sorted(
            best_by_ik14.values(),
            key=lambda x: (x["modified_cosine"], x["modified_matched_peaks"], x["direct_cosine"]),
            reverse=True,
        )[:top_k]

        result = {
            "tool": "search_spectral_analogs",
            "polarity": polarity,
            "query_precursor_mz": round(float(precursor_mz), 5),
            "max_delta_mz_da": max_delta_mz,
            "scanned_reference_spectra": len(sub_items),
            "analogs": ranked,
            "note": (
                "Scores describe same-adduct spectral similarity, not an identity probability. "
                "Use high ModifiedCosine analogs (>=0.5) together with their SMILES scaffold and Δm/z "
                "(e.g., +CH2, +O, +Cl-H, +CF2) to prioritize structurally consistent candidates."
            ),
        }
        if use_cache and not exclude_inchikey14:
            write_json(cache_file, result)
        return result
