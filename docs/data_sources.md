# Data Sources

Status: Implemented for v1

## v1 snapshot (current)

`backend/data/corpus.v1.json` holds 366 courses (205 ECE, 161 CS) for Fall 2026 and GPA records from 2021 on. Deployments load
this file; they never contact a source site.

| Data | Source | Notes |
|---|---|---|
| Courses, descriptions, prerequisites | Official Course Explorer XML API (`courses.illinois.edu/cisapp`) | One request per subject |
| GPA | The `wadefagen/datasets` GPA dataset on GitHub | Averages are weighted by number of students |
| Career directions | Hand-written in `app/ingestion/career_tags.py` | Our judgement, not a university statement |

51 cross-listed entries say only "Same as X. See X." and carry no prerequisites, which once made CS 483 look open to everyone.
`cross_listing_stubs.py` copies 49 of them from the primary listing; CS 429 and CS 493 state their own prerequisites.

Rebuild it with `python -m scripts.build_corpus_snapshot`, then review the diff.

## Earlier ingestion scripts

Status: Deprecated. `catalog.illinois.edu` now answers scripts with a bot challenge. We do not bypass it, so the sections below
are history, not instructions.

## WAF Grade Disparities and Accolades

Status: Implemented for bounded ingestion

Source page:

```text
https://waf.cs.illinois.edu/visualizations/Grade-Disparities-and-Accolades-by-Instructor/
```

CSV source used by the page:

```text
https://waf.cs.illinois.edu/visualizations/Grade-Disparities-and-Accolades-by-Instructor/final.csv
```

Current ingestion boundary:

- Only ECE and CS rows are considered.
- Default limit is 20 GPA/instructor/course rows.
- The source URL is stored on each `gpa_stats` row.
- The script is re-runnable and avoids duplicate GPA rows for the same course, instructor, term, and source URL.
- The first real run ingested 20 source-tagged GPA rows after scanning 2711 CSV rows.

Run:

```bash
cd backend
.venv/bin/python -m scripts.ingest_gpa --limit 20
```

This source is used only for GPA/instructor evidence. It is not the official course catalog and should not be used as the authority for requirements or prerequisites.

## ECE Courses and Prerequisites

Status: Implemented; local full-source validation recorded

Source page:

```text
https://ece.illinois.edu/academics/courses
```

Current ingestion boundary:

- Only ECE course rows from the official ECE page are considered.
- The parser and ingestion seam accept `--limit` for bounded development runs;
  omitting it ingests every parsed row from the source page.
- The source URL is stored on each `courses` row.
- The script is re-runnable and updates existing course title/prerequisite fields.
- The first real run ingested 20 source-tagged ECE course rows.
- The local development database was later expanded to 80 ECE course rows so upper-level systems and AI infrastructure courses such as `ECE 408` and `ECE 411` are available for tool testing.

Run a bounded local development slice:

```bash
cd backend
.venv/bin/python -m scripts.ingest_ece_prereqs --limit 20
```

Run a full ECE source ingestion (this is a live-network/database operation):

```bash
cd backend
.venv/bin/python -m scripts.ingest_ece_prereqs
```

Each live invocation writes a machine-readable manifest under
`artifacts/ingestion/<run-id>/manifest.json`. It contains the source URL,
UTC fetch timestamp, and parsed/inserted/updated/skipped/duplicate counts for
that department. No runtime artifact is committed as project evidence.

This source is used for ECE course titles and prerequisite text. It does not yet parse prerequisite logic into a graph.

## CS Course Catalog

Status: Implemented; local live validation recorded

Source page:

```text
https://catalog.illinois.edu/courses-of-instruction/cs/
```

Current ingestion boundary:

- The parser accepts only CS course headings with a valid `CS <number>` identity.
- It stores the official catalog URL on every inserted or updated `courses` row.
- Prerequisites are stored as source text; malformed or absent prerequisite text
  does not abort the run and is not yet converted into a prerequisite graph.
- Re-running the same source upserts existing courses rather than adding duplicate
  rows. Duplicate course identities within one source response are counted in the
  runtime manifest.

Run a bounded local development slice:

```bash
cd backend
.venv/bin/python -m scripts.ingest_cs_courses --limit 20
```

Run the full CS source ingestion:

```bash
cd backend
.venv/bin/python -m scripts.ingest_cs_courses
```

The parser is covered by saved legacy/current-markup fixtures. On 2026-07-13,
the combined local Docker/PostgreSQL run parsed and upserted 161 CS records;
see the combined coverage gate below. This is source-ingestion evidence, not a
claim that every course has enough descriptive text for high-quality RAG.

## Combined ECE + CS Coverage Gate

Status: Implemented; local live validation recorded

Run both official catalog ingestions in one database session and write one
combined manifest:

```bash
cd backend
.venv/bin/python -m scripts.ingest_course_catalogs --require-minimum-distinct 150
```

The manifest includes two department entries and
`total_distinct_course_count`, queried after both upserts using distinct
`course_id` values restricted to ECE and CS. Run this against the intended
clean evaluation database when using it as evidence for the 150+ resume gate;
the count otherwise includes pre-existing ECE/CS course rows in that database.

For a bounded parser/DB smoke test, use separate explicit limits:

```bash
cd backend
.venv/bin/python -m scripts.ingest_course_catalogs --ece-limit 20 --cs-limit 20
```

On 2026-07-13, a local Docker/PostgreSQL run parsed 407 ECE rows (199 unique
after source duplicates) and 161 CS rows, resulting in **360 distinct ECE/CS
courses**. Its uncommitted runtime manifest is
`backend/artifacts/ingestion/20260713T081430Z-cef53476/manifest.json`.

## Official Catalog Detail Enrichment

Status: Implemented; local live validation recorded

The department listing source provides reliable course identity and many
prerequisites, but its rows do not contain enough description text for semantic
retrieval. The enrichment command reads the official department catalog pages:

```text
https://catalog.illinois.edu/courses-of-instruction/ece/
https://catalog.illinois.edu/courses-of-instruction/cs/
```

It adds source-backed description and credit-hour fields, and preserves an
existing prerequisite when the catalog description omits one. Run:

```bash
cd backend
.venv/bin/python -m scripts.enrich_catalog_details
```

On 2026-07-13, this added or updated official details for 367 distinct
ECE/CS courses. The current real MiniLM ingestion produced 1,057 chunks with
only one course skipped; the increase includes the career-direction metadata
seeded for the selected core courses. See `docs/benchmark_report.md` for the
full comparison and artifact paths.

## Manual Career Tags

Status: Implemented for selected core courses

Career tags are manually curated labels used by the first version of `recommend_courses`.

Current tags include examples such as:

```text
ai_infra
ai_ml
systems
software_engineering
computer_architecture
data_science
robotics_cv
security
gpu_programming
```

Run:

```bash
cd backend
.venv/bin/python -m scripts.seed_career_tags
```

For the AI infrastructure tags to attach, the `courses` table must already contain the configured upper-level courses. With the initial 20-row ECE ingestion, many of these courses are not present yet. Expand the ECE ingestion limit first when you are ready to broaden the dataset:

```bash
cd backend
.venv/bin/python -m scripts.ingest_ece_prereqs --limit 80
.venv/bin/python -m scripts.seed_career_tags
```

Current local development result after expanding ECE/CS ingestion and seeding
the selected core courses:

```text
Seeded career tags for 12/12 configured courses. Missing courses: none.
```

This enables `recommend_courses("ai_infra")` to return tagged courses such as
`ECE 408` and `ECE 411`, and lets retrieval recognize the manually curated
`gpu_programming`/CUDA topic for `ECE 408` in the local development database.

Rules:

- The seed only updates courses already present in the `courses` table.
- It does not create fake course records.
- It is re-runnable.
- These tags are project annotations, not official UIUC metadata.
- Recommendation results should mention that tags are a first-version manual signal when shown in debug or documentation.
