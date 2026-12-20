"""Tool 2 & Tool 5: Indexed PubChemLite SQLite database for fast candidate retrieval & exposure knowledge."""

from __future__ import annotations

import csv
import sqlite3
import threading
import tempfile
from contextlib import closing
from filelock import FileLock
from src.utils.artifacts import file_hash
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from src.config import PUBCHEMLITE_CSV, PUBCHEMLITE_SQLITE
from src.utils.chemistry import (
    extract_inchikey14,
    has_halogens,
    is_oecd_pfas,
    mass_window_da,
    parse_formula,
    ppm_error,
    precursor_to_neutral_mass,
)

METFRAG_CSV_COLUMNS = [
    "Identifier",
    "MonoisotopicMass",
    "MolecularFormula",
    "SMILES",
    "InChI",
    "InChIKey",
    "CompoundName",
    "PubMed_Count",
    "Patent_Count",
    "AnnoTypeCount",
    "AgroChemInfo",
    "BioPathway",
    "DrugMedicInfo",
    "FoodRelated",
    "PharmacoInfo",
    "SafetyInfo",
    "ToxicityInfo",
    "KnownUse",
    "DisorderDisease",
    "Identification",
    "NORMANSLE",
]


def _safe_int(val: Any) -> int:
    try:
        return int(float(val)) if val not in (None, "", "NA", "NaN") else 0
    except (ValueError, TypeError):
        return 0


def _safe_float(val: Any) -> Optional[float]:
    try:
        if val in (None, "", "NA", "NaN"):
            return None
        return float(val)
    except (ValueError, TypeError):
        return None


def build_pubchemlite_sqlite(
    csv_path: Path = PUBCHEMLITE_CSV,
    sqlite_path: Path = PUBCHEMLITE_SQLITE,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Index PubChemLite CSV into a fast SQLite database with exact mass, formula, and FirstBlock indexes."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"PubChemLite CSV not found: {csv_path}")
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    source_hash = file_hash(csv_path)
    with FileLock(str(sqlite_path) + ".lock"):
        if sqlite_path.exists() and not overwrite:
            with closing(sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)) as conn:
                if conn.execute("SELECT source_hash FROM provenance").fetchone()[0] != source_hash:
                    raise ValueError("PubChemLite CSV changed. Run step 01 with --rebuild-sqlite.")
                total, pfas = conn.execute("SELECT COUNT(*), SUM(IsPFAS) FROM compounds").fetchone()
                return dict(sqlite_path=str(sqlite_path), total_rows=total, pfas_rows=pfas, rebuilt=False)

        with tempfile.TemporaryDirectory(dir=sqlite_path.parent) as tmp:
            tmp_path = Path(tmp) / "index.sqlite"
            with closing(sqlite3.connect(tmp_path)) as conn:
                result = _populate(conn, csv_path, source_hash)
            tmp_path.replace(sqlite_path)
        return dict(sqlite_path=str(sqlite_path), rebuilt=True, **result)


def _populate(conn: sqlite3.Connection, csv_path: Path, source_hash: str) -> Dict[str, int]:
    conn.execute("PRAGMA journal_mode = OFF;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("CREATE TABLE provenance(source_hash TEXT NOT NULL)")
    conn.execute("INSERT INTO provenance VALUES (?)", (source_hash,))

    conn.execute(
        """
        CREATE TABLE compounds (
            Identifier TEXT PRIMARY KEY,
            FirstBlock TEXT,
            MonoisotopicMass REAL,
            MolecularFormula TEXT,
            SMILES TEXT,
            InChI TEXT,
            InChIKey TEXT,
            CompoundName TEXT,
            Synonym TEXT,
            XLogP REAL,
            PubMed_Count INTEGER,
            Patent_Count INTEGER,
            AnnoTypeCount INTEGER,
            AgroChemInfo INTEGER,
            BioPathway INTEGER,
            DrugMedicInfo INTEGER,
            FoodRelated INTEGER,
            PharmacoInfo INTEGER,
            SafetyInfo INTEGER,
            ToxicityInfo INTEGER,
            KnownUse INTEGER,
            DisorderDisease INTEGER,
            Identification INTEGER,
            NORMANSLE INTEGER,
            IsPFAS INTEGER
        )
        """
    )

    insert_sql = """
        INSERT OR REPLACE INTO compounds VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?
        )
    """

    batch: List[tuple] = []

    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            mass = _safe_float(row.get("MonoisotopicMass"))
            if mass is None or mass <= 0:
                continue
            ident = str(row.get("Identifier", "")).strip()
            inchikey = str(row.get("InChIKey", "")).strip()
            first_block = str(row.get("FirstBlock", "")).strip().upper() or extract_inchikey14(inchikey)
            formula = str(row.get("MolecularFormula", "")).strip()
            smiles = str(row.get("SMILES", "")).strip()

            # Fast pre-check before calling RDKit SMARTS for OECD PFAS detection
            f_cnt = parse_formula(formula).get("F", 0) if ("F" in formula) else 0
            is_pfas = is_oecd_pfas(smiles=smiles) if f_cnt >= 2 else False

            batch.append(
                (
                    ident,
                    first_block,
                    mass,
                    formula,
                    smiles,
                    str(row.get("InChI", "")).strip(),
                    inchikey,
                    str(row.get("CompoundName", "")).strip(),
                    str(row.get("Synonym", "")).strip()[:200],
                    _safe_float(row.get("XLogP")),
                    _safe_int(row.get("PubMed_Count")),
                    _safe_int(row.get("Patent_Count")),
                    _safe_int(row.get("AnnoTypeCount")),
                    _safe_int(row.get("AgroChemInfo")),
                    _safe_int(row.get("BioPathway")),
                    _safe_int(row.get("DrugMedicInfo")),
                    _safe_int(row.get("FoodRelated")),
                    _safe_int(row.get("PharmacoInfo")),
                    _safe_int(row.get("SafetyInfo")),
                    _safe_int(row.get("ToxicityInfo")),
                    _safe_int(row.get("KnownUse")),
                    _safe_int(row.get("DisorderDisease")),
                    _safe_int(row.get("Identification")),
                    _safe_int(row.get("NORMANSLE")),
                    is_pfas,
                )
            )
            if len(batch) >= 20000:
                conn.executemany(insert_sql, batch)
                batch.clear()

    if batch:
        conn.executemany(insert_sql, batch)

    conn.execute("CREATE INDEX idx_mass ON compounds(MonoisotopicMass);")
    conn.execute("CREATE INDEX idx_formula ON compounds(MolecularFormula);")
    conn.execute("CREATE INDEX idx_firstblock ON compounds(FirstBlock);")
    conn.commit()
    total, pfas = conn.execute("SELECT COUNT(*), SUM(IsPFAS) FROM compounds").fetchone()
    return dict(total_rows=total, pfas_rows=pfas or 0)


class PubChemLiteDB:
    """Thread-safe reader for indexed PubChemLite SQLite database."""

    def __init__(self, sqlite_path: Path = PUBCHEMLITE_SQLITE) -> None:
        self.sqlite_path = Path(sqlite_path)
        self._local = threading.local()

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            if not self.sqlite_path.exists():
                raise FileNotFoundError(
                    f"PubChemLite SQLite index not found: {self.sqlite_path}. "
                    "Run scripts/01_build_database_and_benchmark.py first."
                )
            conn = sqlite3.connect(f"file:{self.sqlite_path}?mode=ro", uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    def get_all_first_blocks(self) -> Set[str]:
        rows = self._conn().execute("SELECT DISTINCT FirstBlock FROM compounds WHERE FirstBlock != ''").fetchall()
        return {r[0] for r in rows}

    def get_by_first_block(self, first_block: str) -> Optional[Dict[str, Any]]:
        fb = extract_inchikey14(first_block)
        if not fb:
            return None
        row = self._conn().execute(
            """
            SELECT * FROM compounds
            WHERE FirstBlock = ?
            ORDER BY Identifier
            LIMIT 1
            """,
            (fb,),
        ).fetchone()
        return dict(row) if row else None

    def get_by_identifiers(self, identifiers: Sequence[str]) -> List[Dict[str, Any]]:
        clean_ids = [str(i).strip() for i in identifiers if str(i).strip()]
        if not clean_ids:
            return []
        placeholders = ",".join("?" for _ in clean_ids)
        rows = self._conn().execute(
            f"SELECT * FROM compounds WHERE Identifier IN ({placeholders})",
            clean_ids,
        ).fetchall()
        by_id = {r["Identifier"]: dict(r) for r in rows}
        return [by_id[cid] for cid in clean_ids if cid in by_id]

    def search_candidates(
        self,
        neutral_mass: Optional[float] = None,
        ppm: float = 5.0,
        formula: Optional[str] = None,
        max_candidates: int = 500,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve candidates from PubChemLite by molecular formula or exact neutral mass window.
        Select by mass error and stable structural identifiers before applying the limit.
        Metadata such as PubMed_Count is reserved for C3 and the exposure tool.
        """
        conn = self._conn()
        if neutral_mass is None and not formula:
            return []
        where, params = [], []
        if formula:
            where.append("MolecularFormula = ?")
            params.append(formula.strip())
        if neutral_mass is not None:
            if ppm <= 0:
                raise ValueError("ppm must be positive")
            delta = mass_window_da(neutral_mass, ppm)
            where.append("MonoisotopicMass BETWEEN ? AND ?")
            params.extend((neutral_mass - delta, neutral_mass + delta))
        order = "FirstBlock, Identifier"
        if neutral_mass is not None:
            order = "ABS(MonoisotopicMass - ?), " + order
            params.append(neutral_mass)
        params.append(max_candidates)
        rows = conn.execute(
            f"SELECT * FROM compounds WHERE {' AND '.join(where)} ORDER BY {order} LIMIT ?",
            params,
        ).fetchall()

        results: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            if neutral_mass is not None:
                item["mass_error_ppm"] = round(ppm_error(neutral_mass, item["MonoisotopicMass"]), 2)
            results.append(item)
        return results

    def search_by_precursor(
        self,
        precursor_mz: float,
        adduct: str = "[M+H]+",
        ppm: float = 5.0,
        formula: Optional[str] = None,
        max_candidates: int = 500,
    ) -> List[Dict[str, Any]]:
        neutral_mass = precursor_to_neutral_mass(precursor_mz, adduct)
        return self.search_candidates(
            neutral_mass=neutral_mass,
            ppm=ppm,
            formula=formula,
            max_candidates=max_candidates,
        )

    @staticmethod
    def write_micro_csv(candidates: List[Dict[str, Any]], output_csv: Path) -> Path:
        """Write a small candidate subset CSV in exact MetFrag LocalCSV schema."""
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(output_csv, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=METFRAG_CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for cand in candidates:
                writer.writerow(cand)
        return output_csv

    @staticmethod
    def classify_contaminant_category(row: Dict[str, Any]) -> str:
        """Assign an environmental contaminant category for stratified evaluation."""
        if row.get("IsPFAS", 0):
            return "PFAS"
        if _safe_int(row.get("AgroChemInfo")) > 0:
            return "Pesticide"
        if _safe_int(row.get("DrugMedicInfo")) > 0 or _safe_int(row.get("PharmacoInfo")) > 0:
            return "Pharmaceutical"
        if _safe_int(row.get("NORMANSLE")) > 0 or _safe_int(row.get("ToxicityInfo")) > 0 or _safe_int(row.get("KnownUse")) > 0:
            return "Industrial_Environmental"
        return "Other_Exposome"

    @staticmethod
    def format_knowledge_record(row: Dict[str, Any]) -> Dict[str, Any]:
        """Extract clean environmental exposure metadata for Tool 5."""
        tags: List[str] = []
        if row.get("IsPFAS", 0):
            tags.append("PFAS(OECD)")
        if _safe_int(row.get("NORMANSLE")) > 0:
            tags.append(f"NORMAN_SuspectList({row['NORMANSLE']})")
        if _safe_int(row.get("AgroChemInfo")) > 0:
            tags.append("Agrochemical/Pesticide")
        if _safe_int(row.get("DrugMedicInfo")) > 0 or _safe_int(row.get("PharmacoInfo")) > 0:
            tags.append("Pharmaceutical")
        if _safe_int(row.get("ToxicityInfo")) > 0 or _safe_int(row.get("SafetyInfo")) > 0:
            tags.append("Toxicity/Safety_Annotated")
        if _safe_int(row.get("FoodRelated")) > 0:
            tags.append("FoodRelated")
        if _safe_int(row.get("KnownUse")) > 0:
            tags.append("KnownCommercialUse")

        halogens = has_halogens(row.get("MolecularFormula"))
        return {
            "identifier": row["Identifier"],
            "inchikey14": row["FirstBlock"],
            "name": row["CompoundName"],
            "formula": row["MolecularFormula"],
            "smiles": row["SMILES"],
            "xlogp": row.get("XLogP"),
            "is_pfas": bool(row["IsPFAS"]) if row.get("IsPFAS") is not None else None,
            "halogens": halogens,
            "environmental_tags": tags,
            "pubmed_count": _safe_int(row.get("PubMed_Count")),
            "patent_count": _safe_int(row.get("Patent_Count")),
            "norman_sle_count": _safe_int(row.get("NORMANSLE")),
            "anno_type_count": _safe_int(row.get("AnnoTypeCount")),
        }
