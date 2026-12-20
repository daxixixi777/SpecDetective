# SpecDetective

**SpecDetective** is a scientific LLM agent and offline-capable local workbench for **environmental contaminant non-target and suspect screening** using high-resolution tandem mass spectrometry (**HRMS/MS**), complemented by source-linked **LC–MS(/MS)** and **GC–MS(/MS)** literature method channel screening.

It combines multi-step LLM reasoning with deterministic local cheminformatics and mass spectrometry engines (`msbuddy`, `PubChemLite`, Java `MetFrag`, `matchms` / `MassBank`, `RDKit`, and curated LC/GC method metadata), enforced by strict anti-hallucination candidate provenance auditing and Schymanski (2014) confidence-level guardrails.

---

## Key Features

### 1. Multi-Step HRMS/MS Identification Agent (`src/agent/`)
- **Thinking-Mode Function Calling**: Drives an OpenAI-compatible reasoning model (default: DeepSeek thinking mode with `reasoning_effort=max` and verbatim multi-turn `reasoning_content` replay, up to 8 steps).
- **Six Local Analytical Tools + Structured Submission (`src/tools/toolbox.py`)**:
  1. `infer_molecular_formulas` (`msbuddy` with `halogen=True`, MS/MS-only) cross-checked against exact-mass formulas in PubChemLite.
  2. `search_pubchemlite_candidates` — Fast SQLite exact-mass (±5 to ±10 ppm) or formula retrieval from PubChemLite Exposomics.
  3. `run_metfrag_scoring` — Local Java `MetFragCommandLine` (2.6.x) in silico fragmentation via micro-CSV acceleration, plus per-peak comparative fragment auditing (`p1..pN`, shared/exclusive/unexplained peaks, and explained intensity fraction).
  4. `search_spectral_analogs` — Same-adduct structural analog search against a zero-leakage MassBank reference library using `matchms` (`ModifiedCosine` and `CosineGreedy`), with automatic Δm/z transformation hints (e.g., `+CH2`, `+O`, `+CF2`, `+Cl-H`).
  5. `get_exposure_knowledge` — Environmental exposomics priors for returned PubChem CIDs (OECD 2021 PFAS SMARTS classification, NORMAN Suspect List Exchange counts, agrochemical/pharmaceutical/toxicity annotations, PubMed and patent counts, XLogP, and halogen composition).
  6. `lookup_pollutant_methods` — Exact full-InChIKey linkage to curated LC/GC literature method records for shortlisted CIDs without introducing new candidates or artificially inflating confidence.
  7. `submit_identification` — Strict Pydantic-validated Schymanski (2014) confidence submission (`Level 2b`, `Level 3`, `Level 4`, or `Level 5`), ranked Top-5 candidates, ordered evidence chain, and analytical rationale.
- **Automated Spectral Cues (`src/utils/chemistry.py`)**: Computes precursor mass defect, Kendrick mass defect `KMD(CF2)`, negative-mode PFAS diagnostic fragments, and common neutral losses (`H2O`, `HF`, `CO`, `HCl`, `CO2`, `HCOOH`, `SO2`, `SO3`).

### 2. Anti-Hallucination & Scientific Safety Guardrails
- **Closed-World Candidate Provenance (`PeakToolbox` & `src/agent/submission.py`)**: Every submitted candidate must match an exact CID observed in tool outputs; invented CIDs, conflicting chemical identities, or duplicate connectivities (InChIKey-14) are blocked and logged in `hallucination_audit`. Incomplete responses truncated by token limits (`finish_reason="length"`) are rejected outright.
- **Local Evidence Gating & Conservative Downgrading (`src/agent/evidence.py`)**:
  - `Level 4` requires an untruncated, unique `msbuddy` molecular formula within 5 ppm with MS/MS peak support and no competing PubChemLite mass formula.
  - `Level 2b` requires a complete, unfiltered MetFrag comparison (≥5 ppm, ≥2 candidates) citing observed `exclusive_peak_ids`. Because algorithmic exclusivity alone cannot confirm chemical specificity, validated `Level 2b` proposals are **conservatively displayed and scored as `Level 3`** while preserving `evidence_audit.proposed_level` and flagging `review_required=True`.
  - Out-of-database unknowns can be honestly abstained as `Level 4` (formula only) or `Level 5` (exact mass only) with zero fabricated candidates.
- **Fail-Closed Input Routing (`src/utils/routing.py`)**: Rejects incompatible metadata (MRM/SRM/SIM/QQQ/GC-EI/MS1) or unlabelled `Q1/Q3` pairs submitted to the HRMS/MS spectrum route.

### 3. Seven Analysis Routes (Offline-First CLI & Local Web Workbench)
Both the single-feature CLI (`scripts/07_demo_single_peak.py`) and the local web workbench (`scripts/09_contest_app.py`) support seven explicit screening modes:

| Route | Mode | Description |
|---|---|---|
| `hrms-msms` | High-resolution MS/MS | Offline deterministic C3 screening + zero-fragment-support top-1 reranking, optional local `msbuddy`/MassBank supplement, or live LLM agent analysis |
| `hrms-ms1` | High-resolution MS1 | Exact-mass (±5 ppm) PubChemLite candidate lookup with literature method linkage |
| `lc-mrm` | LC-MRM transitions | Multi-channel `Q1 -> Q3` lookup requiring 1-to-1 bipartite matching within the same method group |
| `gc-mrm` | GC-MRM transitions | EI/NCI/ECNI `Q1 -> Q3` lookup surfacing shared-channel ambiguity across candidates |
| `lc-ms1` | LC single-stage ions | Single-stage SIM / full-scan `m/z` list screening |
| `gc-ei` | GC-EI diagnostic ions | Characteristic EI `m/z` list screening against fragment-ready GC method records |
| `library` | Literature method browser | Query curated LC/GC method records by name, abbreviation, CAS, molecular formula, or InChIKey |

### 4. Local Web Workbench & Zero-Dependency HTML Showcase
- **Loopback-Only Web Server (`scripts/09_contest_app.py`, `src/contest.py`, `web/`)**: Binds strictly to `127.0.0.1` on an ephemeral port with per-session tokens, Host/Origin checks, strict CSP headers, and single-slot concurrency protection. Features interactive SVG MS/MS fragment plots, local RDKit 2D structure depictions, candidate switching, ambiguity warnings, JSON export, and opt-in live AI execution (`--enable-ai` with per-request confirmation).
  > *Note*: The bundled static frontend UI (`web/`) currently renders Chinese interface labels, while all core Python APIs, prompts, tool schemas, and evaluation pipelines are in English.
- **Standalone Offline Showcase (`scripts/10_build_showcase.py`)**: Bundles seven public reference examples into a single self-contained read-only HTML file that runs in any browser without Python or network access.

### 5. Reproducible Benchmarking & Ablation Framework
- **Zero-Leakage Benchmark Builder (`scripts/01_build_database_and_benchmark.py`)**: Indexes PubChemLite CSV into SQLite with OECD PFAS pre-annotation, samples stratified in-DB and out-of-DB MassBank HRMS/MS benchmarks, and purges all benchmark InChIKey-14 blocks from the MassBank analog reference cache.
- **Six Experimental Conditions (`scripts/04_run_baselines_c2_c3.py`, `scripts/05_run_experiment.py`)**:
  - `C1`: Pure LLM baseline without external tools (locally audited via RDKit SMILES & 15 ppm mass checks).
  - `C2`: MetFrag `FragmenterScore`-only baseline.
  - `C3`: MetFrag + PubChemLite equal-weight baseline (Fragmenter, PubMed, Patent, AnnoTypeCount; Schymanski et al., 2021).
  - `A1`: Full SpecDetective agent (all 6 analytical tools).
  - `A2`: Ablation without environmental knowledge & literature method tools.
  - `A3`: Ablation without MassBank spectral analog search.
- **Reproducible Evaluation & Plotting (`scripts/06_evaluate_and_plot.py`, `scripts/08_evaluate_screening.py`)**: Content-addressed tool caches, immutable run manifests, file-locked atomic checkpoints, Top-1/3/5, MRR@5, Schymanski calibration, candidate provenance violation rates, out-of-DB rejection rates, paired offline screening audits, automated case-study extraction, and 300 dpi PNG/SVG figure generation.

---

## Scope & Limitations

- **Feature-Level Annotation Only**: SpecDetective operates on extracted feature spectra (known precursor `m/z`, explicit adduct, and MS/MS peak table) or extracted monitoring channels. It does **not** parse raw vendor instrument files (`.raw`, `.d`, `.wiff`) or `.mzML`/`.mzXML` chromatograms, nor does it perform peak picking, chromatographic deconvolution, or blank subtraction. Use upstream tools such as MS-DIAL, MZmine, or XCMS to extract feature spectra prior to screening.
- **No MS1 Isotope Envelope or RT Scoring**: MS/MS-only queries do not include MS1 isotopic patterns. Literature retention times, collision energies, and monitoring ions are displayed strictly as source-linked context and are never used to inflate candidate scores or confirm identity.
- **Screening Evidence, Not Level 1 Confirmation**: Ranked candidates represent tentative annotations requiring reference standards or orthogonal expert verification for confirmed identification.

---

## Repository Structure

```text
.
├── src/
│   ├── config.py                 # Centralized paths, tolerances, and dual-API configuration
│   ├── contest.py                # Local workbench backend, RDKit rendering, and route dispatcher
│   ├── experiments.py            # Benchmark selection, run fingerprinting, and atomic checkpoints
│   ├── records.py                # Shared record metadata, error sanitization, and validity checks
│   ├── agent/
│   │   ├── evidence.py           # Local evidence gating for Level 2b and Level 4 claims
│   │   ├── llm_client.py         # OpenAI-compatible client with DeepSeek reasoning replay
│   │   ├── prompts.py            # System prompts for A1/A2/A3 agents and C1 baseline
│   │   ├── spec_detective.py     # Multi-step agent loop and C1 no-tool comparator
│   │   └── submission.py         # Strict Pydantic schemas and anti-hallucination candidate audit
│   ├── tools/
│   │   ├── formula_tool.py       # Tool 1: msbuddy formula inference + PubChemLite cross-check
│   │   ├── pubchemlite_db.py     # Tool 2 & 5: SQLite-indexed PubChemLite & exposure knowledge
│   │   ├── metfrag_tool.py       # Tool 3: Java MetFrag micro-CSV wrapper, C2/C3 & peak comparison
│   │   ├── spectral_tool.py      # Tool 4: matchms ModifiedCosine / CosineGreedy analog search
│   │   ├── method_library.py     # Tool 6 & library route: full-InChIKey LC/GC method linkage
│   │   ├── method_screen.py      # Offline LC/GC MRM, SIM, and EI channel screening
│   │   ├── offline_screen.py     # Deterministic offline HRMS/MS & HRMS-MS1 screening
│   │   └── toolbox.py            # Function-calling schemas, dispatcher, and candidate registry
│   ├── eval/
│   │   ├── metrics.py            # Accuracy, calibration, rejection metrics, and case extraction
│   │   └── plotting.py           # 300 dpi PNG & SVG benchmark figures
│   └── utils/
│       ├── artifacts.py          # Content hashing, versioned cache I/O, and atomic writes
│       ├── chemistry.py          # Adduct math, OECD PFAS SMARTS, Δm/z & spectral cues
│       ├── msp_parser.py         # Streaming MassBank NIST-format MSP parser & peak cleaner
│       └── routing.py            # Input contracts and fail-closed acquisition mode validation
├── scripts/
│   ├── 01_build_database_and_benchmark.py   # Index PubChemLite SQLite & build zero-leakage benchmark
│   ├── 02_test_tools.py                     # Offline end-to-end verification of local MS tools
│   ├── 03_test_api_smoke.py                 # Live multi-turn thinking + tool-calling smoke test
│   ├── 04_run_baselines_c2_c3.py            # Batch C2/C3 MetFrag baselines + cache warm-up
│   ├── 05_run_experiment.py                 # Batch runner for A1, A2, A3, and C1 modes
│   ├── 06_evaluate_and_plot.py              # Matched evaluation reports, case studies & plots
│   ├── 07_demo_single_peak.py               # Single-feature CLI across all 7 routes
│   ├── 08_evaluate_screening.py             # Paired offline HRMS/MS reranking audit vs C3
│   ├── 09_contest_app.py                    # Local loopback HTTP server & preflight `--check`
│   ├── 10_build_showcase.py                 # Build single-file standalone HTML demo
│   └── 11_prepare_wastewater_validation.py  # Build external wastewater PFAS validation benchmark
├── web/
│   ├── index.html                # Local workbench HTML shell
│   ├── app.js                    # Interactive spectrum viewer, route controls & JSON export
│   └── app.css                   # Workbench stylesheet
├── tests/                        # Offline unit & integration test suite (no API key required)
├── example_unknown_peak.txt      # Sample HRMS/MS fragment peak list (PFNA, [M-H]-)
├── requirements.txt              # Python package dependencies
├── .env.example                  # API provider configuration template
└── .gitignore
```

---

## Prerequisites & External Data Setup

Large public databases and binary tools are intentionally excluded from this repository. Follow the steps below to prepare a local runtime environment.

### 1. Software Environment
- **Python 3.11+** (Conda environment recommended)
- **Java 17+ / OpenJDK 21** available on `PATH` (or inside `<repo>/.conda/Library/bin/java.exe` / `<repo>/.conda/bin/java`) for running MetFrag CLI

Install Python dependencies:
```bash
pip install -r requirements.txt
```

### 2. Required External Datasets & Binaries

Create the expected directories and download the public assets into the following paths:

| Asset | Target Path | Source | Required For |
|---|---|---|---|
| **PubChemLite for Exposomics (CSV)** | `database/PubChemLite/PubChemLite_exposomics_<YYYYMMDD>.csv` | [PubChemLite on Zenodo](https://zenodo.org/communities/pubchemlite/) | All HRMS candidate retrieval, MetFrag, exposure priors |
| **MassBank NIST-format MSP** | `database/MassBank/MassBank_NISTformat.msp` | [MassBank Data Releases](https://github.com/MassBank/MassBank-data/releases) | Benchmark building & spectral analog search (`matchms`) |
| **MetFrag CommandLine JAR (2.6.x)** | `tool/MetFragCommandLine/MetFragCommandLine-2.6.11.jar` | [MetFragRelaunched Releases](https://github.com/ipb-halle/MetFragRelaunched/releases) | In silico fragmentation scoring (`C2`, `C3`, offline HRMS/MS, Agent Tool 3) |
| **LC–MS & GC–MS Method Metadata V3.1-RC3** *(optional)* | `database/LC–MS and GC–MS/` (preserving `data/tabular/*.tsv` and `validation/RELEASE_MANIFEST.json`) | Zhou & Xiong, CC BY 4.0, DOI [`10.57760/sciencedb.msdc.00077`](https://doi.org/10.57760/sciencedb.msdc.00077) | `lc-mrm`, `gc-mrm`, `lc-ms1`, `gc-ei`, `library`, and Agent Tool 6 |
| **External Wastewater PFAS Workbook** *(optional)* | `test/Appendix 1.xlsx` | *Environ. Sci. Technol.* 2025, DOI [`10.1021/acs.est.5c07495`](https://doi.org/10.1021/acs.est.5c07495) | Only for `scripts/11_prepare_wastewater_validation.py` |

> **Note on `msbuddy`**: `src/tools/formula_tool.py` explicitly loads `msbuddy`'s local data files to suppress on-demand network fetches during tool execution. Ensure `msbuddy` local data files are initialized once in your Python environment before offline runs.

### 3. API Configuration (Only Needed for Live LLM Modes)

Offline screening, MetFrag baselines (`C2`/`C3`), method channel queries, and unit tests require **no API key**. To run live LLM agent reasoning (`A1`/`A2`/`A3`/`C1` or `--enable-ai`), copy `.env.example` to `.env` and fill in your key:

```bash
cp .env.example .env
```

Environment variables take precedence over `.env`. The LLM client enforces `thinking.type="enabled"` and `reasoning_effort="max"` and requires an endpoint supporting multi-turn `reasoning_content` replay.

---

## Quick Start

### 1. Run Unit Tests (Works Immediately Without Datasets or API Keys)
Tests requiring optional local databases are automatically skipped if those packages are absent:
```bash
python -m unittest discover -s tests -v
```

### 2. Build Local PubChemLite SQLite Index & Zero-Leakage MassBank Benchmark
```bash
python scripts/01_build_database_and_benchmark.py
```
- Indexes `database/PubChemLite/PubChemLite_exposomics_*.csv` into `data/pubchemlite_v2.sqlite`.
- Builds a stratified 100 in-DB + 20 out-of-DB benchmark (`data/benchmark_in_db.jsonl`, `data/benchmark_out_db.jsonl`) and a purged `data/massbank_reference.pkl` with zero InChIKey-14 overlap against the test set.
- To create an isolated named benchmark without touching the default set, set `MSAGENT_BENCHMARK=<name>` before running Step 01.

### 3. Verify Offline Analytical Tools
```bash
python scripts/02_test_tools.py
```

### 4. Single-Peak & Multi-Route CLI Screening
```bash
# Offline HRMS/MS screening using the bundled sample peak file (PFNA, [M-H]-)
python scripts/07_demo_single_peak.py --mz 462.9632 --adduct "[M-H]-" --peaks-file example_unknown_peak.txt --offline

# Live HRMS/MS agent screening (requires valid API key in .env)
python scripts/07_demo_single_peak.py --mz 462.9632 --adduct "[M-H]-" --peaks-file example_unknown_peak.txt

# Offline HRMS MS1 accurate-mass screening (±5 ppm)
python scripts/07_demo_single_peak.py --route hrms-ms1 --mz 462.9632 --adduct "[M-H]-"

# Offline LC-MRM multi-transition screening (requires V3.1-RC3 method dataset)
python scripts/07_demo_single_peak.py --route lc-mrm --polarity negative --ion-source ESI --transition 463 219 --transition 463 419

# Offline GC-MRM single-transition ambiguity screening
python scripts/07_demo_single_peak.py --route gc-mrm --ion-source EI --transition 149 65

# Offline LC-MS1 and GC-EI ion list screening
python scripts/07_demo_single_peak.py --route lc-ms1 --polarity negative --ion-source ESI --ions 195 196.9 198.9
python scripts/07_demo_single_peak.py --route gc-ei --ions 167 305 333 334

# Literature method library lookup
python scripts/07_demo_single_peak.py --route library --query PFNA --platform LC
```

### 5. Launch the Local Web Workbench
```bash
# Purely local offline workbench (opens automatically on http://127.0.0.1:<ephemeral-port>)
python scripts/09_contest_app.py

# Enable opt-in live LLM review button (requires explicit confirmation popup per request)
python scripts/09_contest_app.py --enable-ai

# Run preflight check across all 7 routes, method library, msbuddy, and matchms
python scripts/09_contest_app.py --check

# Bundle the 7 fixed public examples into a standalone offline HTML file
python scripts/10_build_showcase.py --output ./showcase.html
```

---

## Running Benchmark Experiments & Evaluations

### 1. Verify API Multi-Turn Reasoning Compatibility
```bash
python scripts/03_test_api_smoke.py
```

### 2. Run Deterministic MetFrag Baselines (`C2` & `C3`)
Pre-populates the shared MetFrag disk cache reused by agent modes:
```bash
python scripts/04_run_baselines_c2_c3.py --workers 3
```

### 3. Run Agent (`A1`), Ablations (`A2`, `A3`), and Pure LLM Baseline (`C1`)
Use `--limit 5` for an isolated stratified pilot run before full evaluation:
```bash
python scripts/05_run_experiment.py --mode A1 --workers 2
python scripts/05_run_experiment.py --mode C1 --workers 2
python scripts/05_run_experiment.py --mode A2 --workers 2
python scripts/05_run_experiment.py --mode A3 --workers 2
```

### 4. Generate Evaluation Reports, Case Studies & Figures
```bash
# Paired multi-method evaluation, case studies, and 300 dpi PNG/SVG plots
python scripts/06_evaluate_and_plot.py

# Paired offline HRMS/MS screening reranking audit against C3
python scripts/08_evaluate_screening.py
```

All versioned outputs are written under `results/v2/<benchmark-fingerprint>/<method-fingerprint>/` with `manifest.json`, atomic snapshots, and crash-safe resumption.

---

## References & Data Attribution

- **Schymanski Confidence Levels**: Schymanski, E. L. et al. *Identifying Small Molecules via High Resolution Mass Spectrometry: Communicating Confidence*. Environ. Sci. Technol. 2014, 48 (4), 2097–2098.
- **PubChemLite for Exposomics**: Schymanski, E. L. et al. *Empowering Large Chemical Knowledge Bases for Exposomics: PubChemLite Meets MetFrag*. J. Cheminform. 2021, 13, 23.
- **MetFrag**: Ruttkies, C. et al. *MetFrag relaunched: incorporating strategies beyond in silico fragmentation*. J. Cheminform. 2016, 8, 3.
- **msbuddy**: Xing, S. et al. *BUDDY: molecular formula discovery via bottom-up MS/MS interrogation*. Nat. Methods 2023, 20, 881–890.
- **matchms**: Huber, F. et al. *matchms - processing and similarity evaluation of mass spectrometry data*. J. Open Source Softw. 2020, 5 (52), 2411.
- **MassBank**: Horai, H. et al. *MassBank: a public repository for sharing mass spectral data for life sciences*. J. Mass Spectrom. 2010, 45 (7), 703–714.
- **LC–MS(/MS) and GC–MS(/MS) Environmental Method Metadata (V3.1-RC3)**: Zhou, H. & Xiong, X. *A multiplatform LC-MS and GC-MS dataset for targeted and suspect screening of pollutants*. CC BY 4.0, DOI: [`10.57760/sciencedb.msdc.00077`](https://doi.org/10.57760/sciencedb.msdc.00077).
- **External Wastewater PFAS Validation Source**: *Environ. Sci. Technol.* 2025, 59, 24976–24986, DOI: [`10.1021/acs.est.5c07495`](https://doi.org/10.1021/acs.est.5c07495).
