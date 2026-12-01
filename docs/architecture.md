# Architecture and design

Reference detail behind the [README](../README.md): the corpus, each pipeline stage, the design decisions and their trade-offs, and known limitations.

## Corpus

Three US prescribing-information labels from DailyMed, in `data/fda/pdf/`, with
the structured product labeling (SPL) XML they are rendered from in
`data/fda/spl/` as ground truth. `document_id` is the file name (`keytruda`,
`eliquis`, `xarelto`).

| | Keytruda | Eliquis | Xarelto |
|---|---|---|---|
| Drug | pembrolizumab (injection) | apixaban (tablets, oral suspension) | rivaroxaban (tablets, oral suspension) |
| Label version (SPL) | 229, effective 2026-10-16 | 39, effective 2026-08-17 | 65, effective 2026-09-10 |
| Pages | 260 | 72 | 104 |
| Tables (printed captions) | 118 | 19 | 29 |
| Numbered figures | 52 | 5 | 12 |
| Parse (measured) | 754 chunks, 127 tables, 52 figures, 24 s | 198 chunks, 41 tables, 5 figures, 7 s | 279 chunks, 55 tables, 12 figures, 15 s |

**Why these three.** Keytruda is long and table-heavy (adverse reactions per
indication, two-row headers, ~120 tables) with dozens of Kaplan–Meier curves.
Eliquis and Xarelto are both anticoagulants, so they share vocabulary (bleeding,
CrCl, P-gp/CYP3A4, warfarin switching) and only the label makes an answer
correct; they also carry dosing tables, tables split over page breaks, forest
plots and Instructions for Use.

**No OCR is needed.** DailyMed generates the PDFs, so every page has a text
layer; OCR runs on 3 pages, which are blank. The scan path is covered by `tests/test_ocr_gate.py`.

`notebooks/00_fda_data_discovery.ipynb` profiles the corpus: SPL metadata,
document parts, sections, tables and figures, against the SPL counts.

## Pipeline in detail

### Ingestion, stage by stage

| Stage | Module | What it does |
|---|---|---|
| Page text | `src/parsing/page_text.py` | PyMuPDF text layer per page, in reading order (`sort=True`) |
| OCR gate | `src/parsing/ocr.py` | Tesseract runs only on a page with no usable text (under `OCR_MIN_CHARS` **and** fewer than three real words) or a scan. A figure page whose layer is just its caption keeps the caption |
| Sections | `src/parsing/outline.py` | Headings come from the label's own "FULL PRESCRIBING INFORMATION: CONTENTS": a line is a heading only if it is listed. The contents list is not chunked; the Highlights are chunked by their own headings |
| Figures | `src/parsing/images.py`, `src/parsing/figures.py` | Images the label numbers ("Figure N:") get their caption and a rendering, and become image chunks (caption + OCR text for retrieval, the image for the model). With `S3_BUCKET` set, the rendering is uploaded to object storage so the API can read it. Structures, carton art and IFU drawings are not figures |
| Tables | `src/parsing/tables.py` | pdfplumber grids → tables: layout boxes dropped, tables joined across page breaks (each row keeps its page), one- and two-row headers read, the printed caption attached |
| Chunking | `src/parsing/chunker.py` | Packs text to `CHUNK_SIZE_TOKENS` within sections; every chunk carries a prefix (label, page, section) and its top-level section title; table row groups cite their own page |
| Embedding | `src/ingestion/embedder.py` | fastembed: dense `bge-small-en-v1.5` (384-dim) + sparse BM25; cached by chunk text |
| Indexing | `src/repositories/qdrant_repo.py` | Named `dense` + `sparse` vectors; payload carries tenant, workspace, document, version, ACL |

`ComplexPDFParser` (`src/parsing/pipeline.py`) runs the parsing stages;
`IngestionPipeline` (`src/ingestion/pipeline.py`) adds embedding and indexing.

### Answering a question

1. **Retrieve** (`src/retrieval/service.py`): one Qdrant query fuses dense and
   sparse candidates with Reciprocal Rank Fusion, under the caller's tenant filter.
2. **Rerank**: the cross-encoder reads question and chunk together and reorders
   the top `RERANK_TOP_N` (20). Chunks from a label section the question names
   exactly ("contraindications", "drug interactions") get a small ordering bonus.
3. **Abstain?** If the best rerank score is below `ABSTAIN_THRESHOLD` (0.62),
   refuse without calling the model.
4. **Build context** (`src/generation/context_builder.py`): the top
   `CONTEXT_TOP_K` (6) chunks become numbered sources `[1]…[n]`, with a slot for
   a figure ranked just below the cut; figure sources carry the image itself.
5. **Generate** (`src/generation/service.py`) under a system prompt that allows
   only the sources, requires a citation on every claim, numbers exactly as
   written with what they apply to, and a refusal when the sources are silent.
6. **Verify** (`src/generation/citations.py`): every `[n]` must point at a source
   the model received; coverage is the share of factual claims that cite one
   (a cited list or table counts once); an answer that claims nothing is a
   refusal and is reported as an abstention.

## Design decisions

**Section headings come from the label's own contents.** A section-shaped
number at the start of a line is often data: `0.69 (0.52, 0.90)` is a hazard
ratio, `5.1 (4.9, 6.0)` a median with its CI, `2.5 mg, yellow, round` a tablet.
A line is a heading only if its number is listed in "FULL PRESCRIBING
INFORMATION: CONTENTS" and its text starts like the listed title. Every chunk
inherits the section in force across page breaks, so a citation always names a
section. The contents list itself is not chunked: it is only headings and would
match any question that names a section.

**The Highlights are chunked by their own headings.** Each part (BOXED WARNING,
DOSAGE AND ADMINISTRATION, …) is its own chunk, titled "(continued)" when it
runs over the size budget or onto the next page, and records the sections its
statements cross-reference (`see_sections`: "(2.1, 5.2)"). A cross-reference
stays with the statement it closes.

**Text in reading order.** PyMuPDF's default order follows the file's content
stream; on Eliquis it put the Highlights headings and bullets before their text
and part of the Highlights after the contents list. `get_text(sort=True)`
reads top to bottom.

**A short text layer is not an empty one.** On a figure page the text layer is
often just the caption. OCR replaces a short layer only when it has fewer than
three real words, so a caption is never swapped for Tesseract's reading of a
Kaplan–Meier plot.

**OCR on scans, not on digital pages.** A length-only gate trusts a scanner's
noisy text layer; a coverage-only gate would OCR digital pages for nothing. The
gate combines "is this page a scan?" with a quality comparison of the two
readings; `text_quality` measures token shape, so it only ever chooses between
two readings of a scanned page.

**A table is not a pdfplumber grid.** pdfplumber returns one grid per page
region. Boxes drawn around text (Highlights, boxed warning) and empty layout
grids are dropped; a grid reaching the foot of a page followed by an uncaptioned
grid at the top of the next is the same table, joined with a repeated header
removed, and each row keeps its page so row-group chunks cite the right one.
Two-row headers ("KEYTRUDA 200 mg every 3 weeks" over "All Grades (%)") become
one name per column; a header is promoted only when it looks like labels and
unlike the row beneath. The caption is every line from "Table N:" to the
table's top edge: reading only the first line's block cut 44 of 174 captions,
losing trial names such as "AVERROES".

**A figure is what the label numbers.** Kaplan–Meier curves and forest plots
hold results the text does not repeat ("Number at risk", fold changes);
structures, carton art and IFU drawings have no "Figure N:" caption. Only
captioned images become image chunks; the caption is matched above the figure,
then at the foot of the previous page, then below. The chunk text is caption +
OCR text for retrieval; the rendered figure goes to the multimodal model.

**A figure slot in the context.** A figure chunk is short and its OCR noisy, so
the cross-encoder can rank it just below text on the same topic when only the
figure holds the answer. If no figure made the `CONTEXT_TOP_K` cut but one ranks
within `FIGURE_SLOT_WINDOW`, it replaces the last source.

**Named label sections move up.** For "What are the contraindications to
KEYTRUDA?" the cross-encoder scores a long adverse-reactions passage 0.97 and
`4 CONTRAINDICATIONS / None.` 0.81. When a question names one of the fixed label
sections exactly, that section's chunks get a 0.25 ordering bonus. Topic
headings ("1.1 Melanoma") are never matched — they pulled indications above
dosing answers — and abstention still uses the best rerank score. Reciprocal-rank
fusion of hybrid and rerank orders was measured and rejected (lower MRR).

**Abstention uses the reranker's probability, calibrated.** The reranker
returns raw logits with one sigmoid (a second sigmoid once squashed every score
into 0.50–0.73). The threshold is the highest that refuses no answerable
question whose evidence was retrieved.

**Citations are checked per claim.** Every `[n]` must point at a source the
model received (the context builder can drop the last sources when its text
budget runs out). A markdown list or table counts as one cited block when the
citation sits on its lead-in, an item or the line after it; headings are layout;
statements about the sources ("the label does not mention X", "the trials
referenced in the sources are …") are not claims. An answer that claims nothing
is a refusal: it is reported as an abstention and lists no sources.

**Numbers are compared exactly.** A drug-information answer with a wrong dose is
wrong however well it reads. Numeric exactness compares by value, never inside
another number ("0.69" is not in "10.69"), with the unit after it.

**Tenancy is in the payload before auth exists.** Every point carries
`tenant_id`, `workspace_id`, `version_id`, `acl_principals` and `effective_from`
from the first ingest; adding them after 100k documents means a full re-index.

**Authorization is structural.** `QdrantRepository` is the only module that holds
a Qdrant client; every filter is built inside it from a `UserContext`, and a
search without a `tenant_id` clause raises `TenantFilterMissing`. An isolation
bug in RAG does not error — it returns a fluent answer from another tenant's
documents — so the check is loud.

**Point ids are per tenant and workspace.** A point's id is a UUID of
`tenant_id | workspace_id | version_id | page | chunk_no`, so re-ingesting
upserts in place while the same label in two tenants never collides.

**Ingestion dedupes on file content.** The file is hashed first; an identical
file in the same tenant and workspace is `DEDUPLICATED` (no parse, no
embedding), even under a new name. A revised label under the same name is
re-indexed, then that document's chunks from other file hashes are deleted —
new chunks are written first, so the label never disappears from search.

**Object storage, not local disk.** API and worker run on separate hosts. Keys
are content-addressed (`{tenant_id}/originals/{sha256}.pdf`).

**Hybrid retrieval from the first ingest.** Qdrant cannot add a named vector to
existing points, so the collection is created with `dense` and `sparse`. The
repository refuses a vector-width mismatch with both numbers.

**Evaluation matches on page, not chunk id**, so the golden set survives
chunking changes; each relevant page is credited once (crediting it per chunk
produced nDCG above 1.0). RAGAS was evaluated and declined: LLM-as-judge metrics
are slow, costly and nondeterministic, poor properties for a build gate.

**Models are baked into the images.** Fargate storage is ephemeral, so the
embedder, BM25 and the reranker (~2.3 GB) are downloaded at build time into
`/models` (`HF_HOME`, `FASTEMBED_CACHE_PATH`) and loaded with
`HF_HUB_OFFLINE=1`: a task starts in seconds and needs no route to Hugging Face.
fastembed's default cache is under `/tmp`, which the build did not copy, so the
embedder used to be downloaded at every start — and without a network it falls
back to a hash stub that makes retrieval meaningless (`/ready` reports the
active embedder, so a deploy smoke test can catch that). The API image uses
CPU-only torch; Fargate has no GPU.

**Blocking work runs off the event loop.** Retrieval, reranking and the model
call take seconds of CPU or network; the chat handlers run them in FastAPI's
thread pool. Called directly from an `async` handler they froze every other
request, `/ready` included, for the length of a question.

**Celery favours correctness over throughput**: late acks with
`task_reject_on_worker_lost`, prefetch 1, and `max_tasks_per_child=50` because
PyMuPDF and the models leak.

## Known issues

**Abstention catches off-topic questions; the model handles the rest.** The
threshold refuses 4 of 8 unanswerable questions; the others reach the model,
which declined all but one in the last run. A refusal is recognised when the
answer makes no factual claim, or cites nothing and says it cannot answer; a
refusal that cites sources and words its "no" in an unanticipated way can still
be scored as an answer.

**Patient-specific questions get label facts.** Asked whether an 82-year-old,
58 kg patient should switch to XARELTO, the model declines to advise and then
quotes the relevant label passages with citations. Whether that is acceptable
or should be a plain refusal is a product decision; the golden set currently
counts it as a false answer.

**Tables reach the model as their chunks.** The context builder can replace a
table chunk with the full table (`table_uri`), but ingestion never sets
`table_uri`, so a large table is seen through its summary and the row groups
that were retrieved. Comparisons across a whole large table can miss rows.

**Compose hard-codes `EMBEDDING_MODEL`.** It is a literal in
`docker/docker-compose.yml`, so changing `.env` has no effect on the stack.

## Not built, and why

**Reranked and generation evals in CI** — the gate runs hybrid retrieval only.
The reranked eval needs a 2 GB model and ~10 minutes of CPU per run, and the
generation eval costs Bedrock calls; both run on demand.

**PostgreSQL** — not included; document metadata lives in Qdrant payloads. A
relational store is the next step for identity, document ownership and an
audit trail.

**OpenTelemetry** — deferred. Retrieval and generation timings are already
reported per query, and structlog correlates a request across API and worker.

## Roadmap

- Tables as a queryable store, for comparisons across whole tables
- Label version tracking, so answers name the label revision they come from
- HTTPS and a load balancer for multi-user production deployments
