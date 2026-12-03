# Health Data Intermediary Analyzer

A four-stage LLM pipeline that turns a list of company websites into a structured, evidence-backed classification of **health data intermediaries** – organisations whose core role is to connect distinct providers and users of health-related data by enabling or coordinating their sharing, access or joint use.

Each organisation is classified on a research taxonomy with three parts – **Value Creation**, **Value Delivery** and **Value Capture** – 25 fields in total. Every classification comes with a verbatim excerpt from the website that justifies it.

```mermaid
flowchart LR
    A["companies.csv<br/>name, url, country"] --> B["1 · Crawl<br/>Firecrawl"]
    B -->|raw_markdown| C["2 · Slim<br/>drop irrelevant passages"]
    C -->|slimmed_text| D["3 · Summarize<br/>semantic chunks → summaries"]
    D -->|summarized_text| E["4 · Taxonomy<br/>Creation · Delivery · Capture"]
    E --> F["3 result tables<br/>+ 1 combined table"]
```

---

## Table of contents

1. [Pipeline at a glance](#pipeline-at-a-glance)
2. [Setup](#setup)
3. [Quick start](#quick-start)
4. [Stage 1 – Crawling](#stage-1--crawling)
5. [Stage 2 – Slimming](#stage-2--slimming)
6. [Stage 3 – Summarizing](#stage-3--summarizing)
7. [Stage 4 – Running the taxonomy classes](#stage-4--running-the-taxonomy-classes)
8. [The taxonomy](#the-taxonomy)
9. [Configuration reference](#configuration-reference)
10. [Repository layout](#repository-layout)
11. [Extending the taxonomy](#extending-the-taxonomy)
12. [Known limitations](#known-limitations)

---

## Pipeline at a glance

| # | Stage | Module | Input → Output column | Model / service |
|---|-------|--------|-----------------------|-----------------|
| 1 | Crawl | `crawler.py` | company list → `raw_markdown` | [Firecrawl](https://www.firecrawl.dev/) |
| 2 | Slim | `slimmer.py` | `raw_markdown` → `slimmed_text` | OpenAI-compatible chat model |
| 3 | Summarize | `summarizer.py` | `slimmed_text` → `summarized_text` | OpenAI **or** local Ollama; embeddings for chunking |
| 4 | Classify | `analyzer_value_*.py` + `taxonomy_base.py` | `summarized_text` → taxonomy tables | DeepSeek v4 Flash via Academic Cloud |

Every stage reads one CSV and writes one CSV, so each stage can be run, inspected and re-run on its own. The reason for stages 2 and 3 is simple: a crawled website can be hundreds of thousands of characters long, most of it navigation, marketing and legal boilerplate. The taxonomy classifier only needs the passages that describe what the organisation does with data, so the text is reduced step by step before the (more expensive, more careful) classification call.

For scale, in the sample batches in this repository a crawl is typically 250,000–680,000 characters per company, slimming reduces that to roughly 80,000–215,000, and summarizing to roughly 6,000–32,000 characters (see `original_length`, `slimmed_length` and `summarized_length` in the intermediate CSVs).

---

## Setup

**Requirements:** Python 3.10+.

```powershell
git clone https://github.com/Place-Beyond-Bytes/MetaData-Repository-New.git
cd MetaData-Repository-New
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the repository root (it is git-ignored):

```ini
FIRECRAWL_API_KEY=fc-...            # stage 1
OPENAI_API_KEY=sk-...               # stages 2 and 3 (slimming, summarizing, embeddings)
ACADEMIC_CLOUD_API_KEY=...          # stage 4 (taxonomy classification)

# Optional
OPENAI_MODEL=gpt-4.1-mini           # model used for slimming / summarizing
OUTPUT_DIR=outputs                  # default is "output"
MAX_PAGES_PER_COMPANY=35
USE_OLLAMA=false                    # summarize locally instead of with OpenAI
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=granite3.3:8b
```

Verify the setup:

```powershell
python main.py status
```

---

## Quick start

**Input:** a CSV with the columns `name`, `url` and `country` (see [`input/partner_Websites.csv`](input/partner_Websites.csv)).

```csv
name,url,country
Vitagroup,https://www.vitagroup.ag/,Germany
Decentriq,https://www.decentriq.com/,Switzerland
```

**Run everything:**

```powershell
python main.py run-all input/partner_Websites.csv --output-dir outputs
```

**…or run the stages one by one** (recommended for larger batches, because every stage is slow and costs API credits):

```powershell
python main.py crawl        input/partner_Websites.csv -o outputs/raw.csv
python main.py slim         outputs/raw.csv               -o outputs/slimmed.csv
python main.py summarize    outputs/slimmed.csv           -o outputs/summarized.csv
python main.py analyze-value outputs/summarized.csv       -d outputs -p batch1
```

The last command writes four files:

```
outputs/batch1_value_creation.csv
outputs/batch1_value_delivery.csv
outputs/batch1_value_capture.csv
outputs/batch1_value_combined.csv      ← one row per company, all 25 fields + evidence
```

The standalone scripts (`run_crawler.py`, `run_slimmer.py`, `run_summarizer.py`) offer the same stages with extra provider options – see the docstring at the top of each script.

---

## Stage 1 – Crawling

**Code:** [`health_analyzer/crawler.py`](health_analyzer/crawler.py) · **CLI:** `python main.py crawl` · **Script:** `run_crawler.py`

For each company the crawler asks Firecrawl to crawl the website starting at the given URL:

| Parameter | Value |
|-----------|-------|
| `limit` | `MAX_PAGES_PER_COMPANY` (default 35 pages) |
| `maxDepth` | 3 link levels from the start URL |
| `allowExternalLinks` / `allowBackwardLinks` | `false` – stays on the company's own site |
| formats | markdown and HTML |

**Blog / news cap.** News and blog posts are rarely informative about what an organisation *is*, yet they can easily dominate a crawl. After crawling, pages whose URL contains `/news/`, `/blog/`, `/articles/`, `/posts/`, `/stories/` or their German, French, Spanish and Dutch equivalents (`/neuigkeiten/`, `/actualités/`, `/noticias/`, `/nieuws/`) are limited to **3 pages per path**. All other pages are kept.

**Cleaning.** The markdown of each kept page is normalised (whitespace collapsed, markdown markers and unusual characters removed) and all pages are concatenated into one text per company. The crawler waits 45 seconds between companies to respect Firecrawl's rate limits.

**Output** (`raw_crawled_data.csv`):

| Column | Meaning |
|--------|---------|
| `company_name`, `url`, `country`, `domain` | identity of the organisation |
| `raw_markdown` | concatenated, cleaned text of all kept pages |
| `content_length` | length of `raw_markdown` in characters |

---

## Stage 2 – Slimming

**Code:** [`health_analyzer/slimmer.py`](health_analyzer/slimmer.py) · **CLI:** `python main.py slim` · **Script:** `run_slimmer.py`

Slimming is **extractive** – the model deletes, it does not rewrite.

1. **Chunking.** `raw_markdown` is split into chunks of at most 16,000 characters with LangChain's `MarkdownTextSplitter`, which prefers to break at headings and paragraph boundaries and uses no overlap. (`--simple-chunking` in `run_slimmer.py` switches to a `RecursiveCharacterTextSplitter` with 500 characters of overlap.)
2. **Filtering.** Each chunk is sent to an OpenAI-compatible chat model (`temperature 0.1`, `max_tokens 3000`) with a prompt that says: return *only* the unchanged relevant text segments, keep the original wording, add no commentary. Passages are kept if they concern services, data types and categories, transparency, dataset offerings, monetisation, clients and partners, contact information or technical/business details. Marketing fluff, news and blogs, careers, policies, navigation and header/footer text are dropped.
3. **Merging.** The filtered chunks are joined back together. If the model returns nothing for a chunk, the first 1,000 characters of that chunk are kept as a fallback so no part of the site silently disappears.

Requests are retried up to three times with exponential backoff (rate-limit aware) and spaced one second apart.

**Output** (`slimmed_text_data.csv`): the identity columns plus `original_length`, `slimmed_length`, `slimmed_text` and `chunking_method`.

---

## Stage 3 – Summarizing

**Code:** [`health_analyzer/summarizer.py`](health_analyzer/summarizer.py) · **CLI:** `python main.py summarize` · **Script:** `run_summarizer.py`

Slimmed text can still be long and repetitive (several pages that all describe the same platform). Summarizing condenses it into a compact, continuous text that preserves what the taxonomy needs.

1. **Semantic chunking.** Instead of cutting at fixed sizes, LangChain's `SemanticChunker` embeds the sentences and starts a new chunk where the meaning shifts most (percentile breakpoint at 98). Embeddings come from OpenAI (default, fast) or from a local Ollama model (`--use-ollama-embeddings`, slower).
2. **Chunk summaries.** Each chunk is summarised by an LLM – either OpenAI or a local **Ollama** model (`--ollama`) – into continuous prose of under 2,000 characters (`temperature 0.3`). The prompt forbids inventing information and tells the model to summarise *only* the given segment, not the company as a whole, because the segments are recombined afterwards.
3. **Combining.** The chunk summaries are concatenated. If the result still exceeds 40,000 characters, a final meta-summary pass condenses it.

Choosing providers:

```powershell
# OpenAI embeddings + local summarizer
python run_summarizer.py outputs/slimmed.csv -o outputs/summarized.csv --ollama --ollama-model "granite3.3:8b" --api-key $env:OPENAI_API_KEY --use-openai-embeddings

# Fully local
python run_summarizer.py outputs/slimmed.csv -o outputs/summarized.csv --ollama --ollama-model "granite3.3:8b" --use-ollama-embeddings

# Fully OpenAI
python run_summarizer.py outputs/slimmed.csv -o outputs/summarized.csv --openai --api-key $env:OPENAI_API_KEY --use-openai-embeddings
```

**Output** (`summarized_text_data.csv`): identity columns, `slimmed_length`, `summarized_length`, **`summarized_text`**, and provenance columns (`chunking_method`, `llm_provider`, `llm_model`, `embedding_provider`) so every row records how it was produced.

---

## Stage 4 – Running the taxonomy classes

**Code:** [`taxonomy_base.py`](health_analyzer/taxonomy_base.py), [`analyzer_value_creation.py`](health_analyzer/analyzer_value_creation.py), [`analyzer_value_delivery.py`](health_analyzer/analyzer_value_delivery.py), [`analyzer_value_capture.py`](health_analyzer/analyzer_value_capture.py), [`taxonomy_combiner.py`](health_analyzer/taxonomy_combiner.py) · **CLI:** `python main.py analyze-value`

### Class design

The three taxonomy parts are thin subclasses of one shared base class, so the prompts, parsing and validation cannot drift apart:

```
TaxonomyAnalyzer                      taxonomy_base.py   – prompt, API call, parsing, evidence checks, CSV export
├── ValueCreationAnalyzer             analyzer_value_creation.py   – 2 intermediary fields + 7 dimensions
├── ValueDeliveryAnalyzer             analyzer_value_delivery.py   – 11 dimensions
└── ValueCaptureAnalyzer              analyzer_value_capture.py    – 5 dimensions
TaxonomyCombiner                      taxonomy_combiner.py         – runs all three and merges the tables
```

A subclass only declares its `fields`, a list of `FieldSpec` objects. A `FieldSpec` holds the output column header, the instruction text shown to the model, the list of **allowed labels**, whether exactly one label is expected, and a fallback label. The helper `taxonomy_dimension(...)` builds a `FieldSpec` from a dimension name, a focus sentence and `(label, description)` pairs, so every dimension is phrased identically.

### What happens for one company

1. **Prompt assembly.** One prompt per company *per analyzer* contains: general instructions, the evidence rules, one block per field (definition plus numbered characteristics with descriptions), the required JSON shape, the organisation name and the `summarized_text`. All fields of an analyzer are answered in a single call.
2. **Model call.** DeepSeek v4 Flash (`deepseek-v4-flash-0731`) is called through the OpenAI-compatible Academic Cloud endpoint with `temperature 0.1` and a large token budget (50,000) that leaves room for the model's internal reasoning before the JSON answer. Failed or empty responses are retried up to three times with exponential backoff. One second is waited between companies.
3. **Parsing.** The JSON object is extracted from the response. For each field there is an answer key and a companion `<field>_evidence` key.
4. **Normalisation.** Labels are split on `;`, de-duplicated and put in the order in which they are listed in the taxonomy. Labels that are not part of the taxonomy are kept but logged as warnings; fields that should have exactly one label log a warning if the model returned several.
5. **Evidence enforcement.** Evidence is mandatory. If a field has a real answer but **no** supporting excerpt, the answer is replaced by the field's fallback (`Insufficient information`, or `Unclear` for the two intermediary fields) – an unsupported answer is discarded rather than trusted. Excerpts are also checked against the input text; any excerpt that does not appear verbatim (after whitespace and case normalisation) is logged as a warning, which makes hallucinated quotes easy to find.
6. **Export.** Results are written as `Company Name, URL, <field>, <field> (Evidence), …`.

If a company has no usable text or the API call fails, the row is written with `Unknown` values and an `ERROR: …` message in the first column, so one failing company never aborts a batch.

### The general instructions every prompt contains

- Decide **only** from the scraped text – no prior knowledge about the organisation or its sector.
- Never infer a characteristic from what the text *doesn't* mention. Characteristics that describe an absence (e.g. *Raw pass-through*, *None (flat)*, *Free at point of access*) require an explicit statement. A missing price list therefore means `Insufficient information`, **not** `Free at point of access`.
- Use only the listed labels, spelled exactly as shown, so outputs can be aggregated and clustered.
- Return all supported labels separated by `; ` where several apply, or exactly one label where the dimension asks for one.
- If the text does not allow a decision, return `Insufficient information`.
- Give 1–3 verbatim excerpts (max. 25 words each) as evidence.

### Running the analyzers

All three at once, plus the combined table (this is what `analyze-value` does):

```powershell
python main.py analyze-value outputs/summarized.csv -d outputs -p batch1
# equivalent: python -m health_analyzer.taxonomy_combiner run outputs/summarized.csv -d outputs -p batch1
```

Each table is saved as soon as its analyzer has finished, so a failure in the third analyzer does not lose the first two.

A single analyzer:

```powershell
python -m health_analyzer.analyzer_value_creation outputs/summarized.csv -o outputs/creation.csv
python -m health_analyzer.analyzer_value_delivery outputs/summarized.csv -o outputs/delivery.csv
python -m health_analyzer.analyzer_value_capture  outputs/summarized.csv -o outputs/capture.csv
```

Merge result tables that already exist:

```powershell
python main.py combine-value outputs/creation.csv outputs/delivery.csv outputs/capture.csv -o outputs/combined.csv
```

The combiner joins on `Company Name` (case-, whitespace- and Unicode-insensitive), keeps companies that are missing from one table (with empty cells), and keeps repeated names aligned instead of multiplying rows.

From Python:

```python
from health_analyzer.analyzer_value_creation import ValueCreationAnalyzer
from health_analyzer.taxonomy_combiner import run_combined_analysis_pipeline

paths = run_combined_analysis_pipeline("outputs/summarized.csv", output_dir="outputs", prefix="batch1")
print(paths["combined"])

analyzer = ValueCreationAnalyzer()
result = analyzer.analyze_company("Example Org", "https://example.org", "summarized website text …")
print(result.values["value_creation_logic"], "|", result.values["value_creation_logic_evidence"])
```

---

## The taxonomy

Labels marked *(single)* allow exactly one value; all others allow several, separated by `; `. Every field also has an evidence column.

### Value Creation – *how does the intermediary create value?*

| Field | Characteristics |
|-------|-----------------|
| Health Data Intermediary *(single)* | Yes · No · Unclear – is connecting separate data providers and users a core role? |
| Data Intermediary *(single)* | Yes · No · Unclear – does it operate a platform that brokers data sharing between distinct organisations? |
| Value Creation Logic | Matchmaking · Brokered intermediation · Analytics-enabled enrichment · Research infrastructure provision · Compliance / trust intermediation · Access enablement |
| Key Activity | Data integration & harmonisation · Matching / discovery · Data curation & quality work · Analytics-as-a-service · Ecosystem orchestration · Secure infrastructure-as-a-service |
| Data Work Intensity | Raw pass-through · Light structuring (metadata only) · Heavy harmonisation (FHIR / OMOP mapping) · Synthetic / derived data generation |
| Governance Model | Centralised · Federated (data stays at source) · Decentralised (data-sovereign) · Contractual / agreement-based governance |
| Network Effect Type | Same-side · Cross-side (matching-driven) · Data-driven |
| Unique Selling Proposition (USP) | Aggregation novelty · Access novelty · Analytical novelty · Regulatory / trust novelty |
| Interoperability Standards | Proprietary / non-standardised · Single-standard conformant (FHIR, OMOP) · Standard-agnostic with mapping services · Federated semantic layer |

### Value Delivery – *what is delivered, to whom, and how?*

| Field | Characteristics |
|-------|-----------------|
| Data Category (EHDS Art. 51-aligned) | EHR / clinical · Genomic & omics · Registries · Wellness / lifestyle · Administrative / claims · Biobank-linked · Public health surveillance · Aggregated / statistical |
| Data Primacy | Primary (purpose-collected) · Secondary (repurposed) |
| Data Structure | Structured · Semi-structured · Unstructured · Multi-modal (incl. imaging / signal) · Encrypted |
| Data Lifecycle Position | Collection point · Harmonisation / curation layer · Access / discovery layer · Analytics / reuse layer · Full-stack |
| Identifiability State at Exchange | Identifiable · Pseudonymised · Anonymised · Synthetic · Aggregated · Customer dependent · Customer type dependent |
| Access Modality (Receiver) | Download / export · Secure processing environment (data-stays-put) · Federated query |
| Demand-Side Participants (Customers) | Pharma / biotech · Academic research · Hospitals / HCPs · MedTech / digital health startups · Insurers / payers · Public sector / regulators |
| Supply-Side Participants (Data Providers) | Hospitals / clinical networks · Registries · Biobanks · Patients / citizens (direct) · Wearable / app vendors · Insurers · Multi-source aggregators |
| Marketplace Participant Configuration | B2B · C2B (patient-mediated) · B2C · B2G |
| Geographic Scope *(single)* | National · Regional (e.g., EEA) · Global |
| Data Value Chain Delivery | In-house · Contractor-based · Co-produced |

### Value Capture – *how does the intermediary earn and share value?*

| Field | Characteristics |
|-------|-----------------|
| Revenue Model | Commission / transaction fee · Subscription / membership · Licensing (per-dataset) · Access fee (tiered) · Analytics-as-service fee · Public funding / grant-based |
| Revenue Source Side *(single)* | Demand-side pays · Supply-side pays · Both sides pay · Third-party pays |
| Price Discovery Mechanism | Set / fixed · Provider-set · Negotiated bilateral · Auction / bid-based · Free at point of access |
| Price Discrimination Basis | None (flat) · Volume-based · User-type-based (academic vs commercial) · Use-case-based (research vs product dev) · Service / Feature-tiered |
| Surplus-Sharing Structure *(single)* | Platform-retentive · Provider-favouring · Equitable split · Public-good redistribution |

The full definition of every characteristic is in the analyzer modules; those texts are exactly what the model sees.

---

## Configuration reference

All settings live in [`health_analyzer/config.py`](health_analyzer/config.py) and can be set through environment variables or `.env`.

| Variable | Default | Used by |
|----------|---------|---------|
| `FIRECRAWL_API_KEY` | – | crawl |
| `OPENAI_API_KEY` | – | slim, summarize, OpenAI embeddings |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | slim, summarize (any OpenAI-compatible endpoint) |
| `OPENAI_MODEL` | `gpt-3.5-turbo` | slim, summarize |
| `USE_OLLAMA` | `false` | summarize (`run-all`) |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `gemma2:27b` | summarize, Ollama embeddings |
| `ACADEMIC_CLOUD_API_KEY` | – | taxonomy analysis |
| `ACADEMIC_CLOUD_BASE_URL` | `https://chat-ai.academiccloud.de/v1` | taxonomy analysis |
| `MAX_PAGES_PER_COMPANY` | `35` | crawl |
| `OUTPUT_DIR` | `output` | default location of all result files |

`python main.py config-info` prints the active values.

---

## Repository layout

```
.
├── main.py                       CLI entry point (crawl / slim / summarize / analyze-value / run-all / …)
├── run_crawler.py                standalone stage 1
├── run_slimmer.py                standalone stage 2
├── run_summarizer.py             standalone stage 3
├── requirements.txt
├── health_analyzer/
│   ├── cli.py                    click commands
│   ├── config.py                 settings (env / .env)
│   ├── models.py                 CompanyData, CrawlResult
│   ├── utils.py                  logging, CSV helpers, text cleaning
│   ├── crawler.py                stage 1 – Firecrawl crawl
│   ├── slimmer.py                stage 2 – extractive slimming
│   ├── summarizer.py             stage 3 – semantic chunking + summaries
│   ├── taxonomy_base.py          stage 4 – shared TaxonomyAnalyzer, FieldSpec, prompt + evidence logic
│   ├── analyzer_value_creation.py
│   ├── analyzer_value_delivery.py
│   ├── analyzer_value_capture.py
│   └── taxonomy_combiner.py      run all three analyzers and merge their tables
├── input/                        sample input lists and test batches
└── outputs/                      sample intermediate and result tables
```

---

## Extending the taxonomy

- **Change or add a characteristic:** edit the `characteristics=[…]` list of the dimension in the relevant `analyzer_value_*.py`. Labels are validated against that list automatically.
- **Add a dimension:** append a `taxonomy_dimension(...)` call to the module's dimension list. The prompt, the JSON schema, the evidence column and the CSV header are all generated from it.
- **Add a whole taxonomy part:** subclass `TaxonomyAnalyzer`, set `analysis_name`, `default_output_filename` and `fields`, and register it in `ANALYZERS` in `taxonomy_combiner.py`.

---

## Known limitations

- **Evidence is checked, not proven.** Missing evidence downgrades an answer to the fallback label; excerpts that are not found verbatim are only logged as warnings. Review the logs and the evidence columns for important results.
- **Single-source text.** Classifications reflect what the organisation says about itself on its own website. Absence of information yields `Insufficient information`, not "No".
- **Crawling is slow by design** (45 s between companies) and depends on Firecrawl's coverage; JavaScript-heavy or login-protected sites may yield little text.
- **LLM output is not fully deterministic**, even at low temperature. Re-running a batch can change borderline labels.
- API calls to third-party services send website text; do not process content you are not allowed to share with those providers.
