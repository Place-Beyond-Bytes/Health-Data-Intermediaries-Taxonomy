# Health Data Intermediary Analyzer

A three-stage LLM pipeline that turns a list of company websites into a structured, evidence-backed classification of **health data intermediaries** – organisations whose core role is to connect distinct providers and users of health-related data by enabling or coordinating their sharing, access or joint use.

Each organisation is classified on a research taxonomy with three parts – **Value Creation**, **Value Delivery** and **Value Capture** – 25 fields in total. **Every label is backed by a verbatim quote from the website, and every quote carries the URL of the page it was found on.** Quotes are checked by code against the stored website text; labels without a verifiable quote are dropped.

```mermaid
flowchart LR
    A["companies.csv<br/>name, url, country"] --> B["1 · Crawl<br/>Firecrawl"]
    B -->|pages.jsonl<br/>one record per page| C["2 · Select<br/>passages with IDs,<br/>DeepSeek keeps the relevant ones"]
    C -->|passages.jsonl| D["3 · Classify<br/>Creation · Delivery · Capture<br/>label + passage_id + quote"]
    D --> V["verify quotes<br/>→ page URL"]
    V --> F["result tables<br/>+ evidence tables"]
```

---

## Table of contents

1. [Pipeline at a glance](#pipeline-at-a-glance)
2. [Setup](#setup)
3. [Quick start](#quick-start)
4. [Stage 1 – Crawling](#stage-1--crawling)
5. [Stage 2 – Selecting passages](#stage-2--selecting-passages)
6. [Stage 3 – Running the taxonomy classes](#stage-3--running-the-taxonomy-classes)
7. [The output tables](#the-output-tables)
8. [The taxonomy](#the-taxonomy)
9. [Configuration reference](#configuration-reference)
10. [Repository layout](#repository-layout)
11. [Extending the taxonomy](#extending-the-taxonomy)
12. [Tests](#tests)
13. [Legacy slim / summarize route](#legacy-slim--summarize-route)
14. [Known limitations](#known-limitations)

---

## Pipeline at a glance

| # | Stage | Module | Input → Output | Model / service |
|---|-------|--------|----------------|-----------------|
| 1 | Crawl | `crawler.py` | company list → `pages.jsonl` (one record per page) | [Firecrawl](https://www.firecrawl.dev/) |
| 2 | Select | `passages.py`, `selector.py` | `pages.jsonl` → `passages.jsonl` (passages with IDs, `selected` flag) | DeepSeek v4 Flash via Academic Cloud |
| 3 | Classify + verify | `analyzer_value_*.py` + `taxonomy_base.py` | `passages.jsonl` → result tables + evidence tables | DeepSeek v4 Flash via Academic Cloud |

Every stage reads one file and writes one file, so each stage can be run, inspected and re-run on its own. A crawled website can be hundreds of thousands of characters long, most of it navigation, marketing and legal boilerplate. Stage 2 therefore reduces it to the passages that describe what the organisation does with data – **without rewriting any text**. That is what keeps the evidence traceable: the classifier only ever sees verbatim website passages whose page URL is known.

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
ACADEMIC_CLOUD_API_KEY=...          # stages 2 and 3 (passage selection, taxonomy classification)

# Optional
OUTPUT_DIR=outputs                  # default is "output"
MAX_PAGES_PER_COMPANY=35
MAX_SELECTED_CHARS=40000            # text per company that is passed on to the classifier
```

`OPENAI_API_KEY`, Ollama and the other legacy settings are only needed for the [legacy route](#legacy-slim--summarize-route).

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
python main.py crawl         input/partner_Websites.csv -o outputs/pages.jsonl
python main.py select        outputs/pages.jsonl        -o outputs/passages.jsonl
python main.py analyze-value outputs/passages.jsonl     -d outputs -p batch1
```

The last command writes:

```
outputs/batch1_value_creation.csv            ┐
outputs/batch1_value_delivery.csv            ├ one row per company: label + evidence column per field
outputs/batch1_value_capture.csv             ┘
outputs/batch1_value_combined.csv            ← one row per company, all 25 fields + evidence
outputs/batch1_value_creation_evidence.csv   ┐
outputs/batch1_value_delivery_evidence.csv   ├ one row per quote: field, label, quote, page URL
outputs/batch1_value_capture_evidence.csv    ┘
outputs/batch1_value_evidence.csv            ← all quotes of the three parts in one table
```

An interrupted crawl can be continued with `python main.py crawl … --resume`: companies that are already in the output file are skipped.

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

**One record per page.** Pages are *not* concatenated: the page URL travels with the text from here on. The markdown is stored exactly as crawled (the light cleaning happens in stage 2), and a company's pages are appended to the output file as soon as the company is done, so an interrupted run loses nothing. The crawler waits 45 seconds between companies to respect Firecrawl's rate limits.

**Output** (`pages.jsonl`, one JSON object per line):

| Field | Meaning |
|-------|---------|
| `company_name`, `url`, `country`, `domain` | identity of the organisation |
| `page_url`, `title` | the page |
| `crawled_at` | UTC timestamp of the crawl |
| `markdown` | the page's markdown as returned by Firecrawl |
| `error` | only on the single placeholder record of a company that yielded no pages |

---

## Stage 2 – Selecting passages

**Code:** [`health_analyzer/passages.py`](health_analyzer/passages.py), [`health_analyzer/selector.py`](health_analyzer/selector.py) · **CLI:** `python main.py select`

Selection is **extractive by ID** – the model chooses passages, it never rewrites them.

1. **Segmentation** (no LLM). Each page is cleaned lightly (images removed, links reduced to their text, blank lines tidied; headings and line breaks are kept) and cut into passages of at most 2,000 characters at heading and paragraph boundaries. Every passage gets a stable ID such as `P03-S012` (page 3, passage 12) and remembers its page URL, title and heading path. Blocks that already occurred on an earlier page (menus, footers, cookie notices) and tiny fragments (`Home`) are dropped, so a repeated text is attributed to the first page that contains it.
2. **Selection.** The passages of a company are sent to DeepSeek in batches of about 20,000 characters. The model returns `{"keep": [{"id": "P03-S012", "score": 3}, …]}` – the IDs of passages that describe services, data, participants, access, governance or the business model, with a relevance score from 1 to 3. If a response cannot be used, the whole batch is kept (nothing silently disappears).
3. **Budget.** If the selected passages exceed `MAX_SELECTED_CHARS` (default 40,000 characters), the lowest-scoring passages are dropped first; ties are resolved in favour of earlier passages. The remaining passages keep their document order.

**Output** (`passages.jsonl`, one line per passage – *all* passages are kept, with `selected` marking the ones the classifier will see):

| Field | Meaning |
|-------|---------|
| `company_name`, `company_url` | identity of the organisation |
| `passage_id` | e.g. `P03-S012`, unique within a company |
| `page_url`, `page_title`, `heading` | where the passage comes from |
| `text` | the passage text, exactly what the models see |
| `selected`, `score` | result of the selection |

A company without any passage is written as a single record with an empty `passage_id`, so it still appears (as an `ERROR: No valid content` row) in the result tables.

---

## Stage 3 – Running the taxonomy classes

**Code:** [`taxonomy_base.py`](health_analyzer/taxonomy_base.py), [`analyzer_value_creation.py`](health_analyzer/analyzer_value_creation.py), [`analyzer_value_delivery.py`](health_analyzer/analyzer_value_delivery.py), [`analyzer_value_capture.py`](health_analyzer/analyzer_value_capture.py), [`taxonomy_combiner.py`](health_analyzer/taxonomy_combiner.py) · **CLI:** `python main.py analyze-value`

### Class design

The three taxonomy parts are thin subclasses of one shared base class, so the prompts, parsing and validation cannot drift apart:

```
TaxonomyAnalyzer                      taxonomy_base.py   – prompt, API call, parsing, evidence verification, CSV export
├── ValueCreationAnalyzer             analyzer_value_creation.py   – 2 intermediary fields + 7 dimensions
├── ValueDeliveryAnalyzer             analyzer_value_delivery.py   – 11 dimensions
└── ValueCaptureAnalyzer              analyzer_value_capture.py    – 5 dimensions
TaxonomyCombiner                      taxonomy_combiner.py         – runs all three and merges the tables
```

A subclass only declares its `fields`, a list of `FieldSpec` objects. A `FieldSpec` holds the output column header, the instruction text shown to the model, the list of **allowed labels**, whether exactly one label is expected, and a fallback label. The helper `taxonomy_dimension(...)` builds a `FieldSpec` from a dimension name, a focus sentence and `(label, description)` pairs, so every dimension is phrased identically.

### What happens for one company

1. **Prompt assembly.** One prompt per company *per analyzer* contains: general instructions, the evidence rules, one block per field (definition plus numbered characteristics with descriptions), the required JSON shape, the organisation name and the selected passages, grouped by page (`=== PAGE: <url> | <title> ===`, then `[P03-S012] passage text`). All fields of an analyzer are answered in a single call.
2. **Model call.** DeepSeek v4 Flash (`deepseek-v4-flash-0731`) is called through the OpenAI-compatible Academic Cloud endpoint with `temperature 0.1` and a large token budget (50,000) that leaves room for the model's internal reasoning before the JSON answer. Failed or empty responses are retried up to three times with exponential backoff. One second is waited between companies.
3. **Parsing.** The JSON object is extracted from the response. For each field there is an answer key and a companion `<field>_evidence` key whose value is a list of `{"label", "passage_id", "quote"}` objects – at least one per returned label.
4. **Normalisation.** Labels are split on `;`, de-duplicated and put in the order in which they are listed in the taxonomy. Labels that are not part of the taxonomy are kept but logged as warnings; fields that should have exactly one label log a warning if the model returned several.
5. **Quote verification.** Every quote is looked up in the passages (case-, punctuation-, markdown- and whitespace-insensitive, whole words only; `...` may join parts of one passage). The quote is accepted if it is found in the cited passage (`exact`) or – if the model cited the wrong ID – in another passage, in which case the ID and page URL are corrected (`other_passage`). The page URL of the passage that contains the quote is attached to it.
6. **Repair.** Quotes that cannot be found but cite an existing passage get one repair attempt: a single extra call per company and analyzer asks the model to copy a supporting excerpt from exactly that passage (or to say that there is none). Repaired quotes are verified again.
7. **Evidence enforcement.** A label is kept only if at least one of its quotes was found. Labels without a verifiable quote are dropped (and logged); if no label remains, the answer becomes the field's fallback (`Insufficient information`, or `Unclear` for the two intermediary fields). A hallucinated quote can therefore never support an answer.
8. **Export.** See [The output tables](#the-output-tables).

If a company has no usable text or the API call fails, the row is written with `Unknown` values and an `ERROR: …` message in the first column, so one failing company never aborts a batch.

### The general instructions every prompt contains

- Decide **only** from the scraped text – no prior knowledge about the organisation or its sector.
- Never infer a characteristic from what the text *doesn't* mention. Characteristics that describe an absence (e.g. *Raw pass-through*, *None (flat)*, *Free at point of access*) require an explicit statement. A missing price list therefore means `Insufficient information`, **not** `Free at point of access`.
- Use only the listed labels, spelled exactly as shown, so outputs can be aggregated and clustered.
- Return all supported labels separated by `; ` where several apply, or exactly one label where the dimension asks for one.
- If the text does not allow a decision, return `Insufficient information`.
- For every returned label give 1–3 verbatim excerpts (max. 25 words each) as evidence, each with the ID of the passage it is copied from.

### Running the analyzers

All three at once, plus the combined table (this is what `analyze-value` does):

```powershell
python main.py analyze-value outputs/passages.jsonl -d outputs -p batch1
# equivalent: python -m health_analyzer.taxonomy_combiner run outputs/passages.jsonl -d outputs -p batch1
```

Each table (and its evidence table) is saved as soon as its analyzer has finished, so a failure in the third analyzer does not lose the first two.

A single analyzer:

```powershell
python -m health_analyzer.analyzer_value_creation outputs/passages.jsonl -o outputs/creation.csv
python -m health_analyzer.analyzer_value_delivery outputs/passages.jsonl -o outputs/delivery.csv
python -m health_analyzer.analyzer_value_capture  outputs/passages.jsonl -o outputs/capture.csv
```

Merge result tables that already exist:

```powershell
python main.py combine-value outputs/creation.csv outputs/delivery.csv outputs/capture.csv -o outputs/combined.csv
```

The combiner joins on `Company Name` (case-, whitespace- and Unicode-insensitive), keeps companies that are missing from one table (with empty cells), and keeps repeated names aligned instead of multiplying rows.

From Python:

```python
from health_analyzer.analyzer_value_creation import ValueCreationAnalyzer
from health_analyzer.passages import load_company_passages
from health_analyzer.taxonomy_combiner import run_combined_analysis_pipeline

paths = run_combined_analysis_pipeline("outputs/passages.jsonl", output_dir="outputs", prefix="batch1")
print(paths["combined"], paths["evidence"])

company = load_company_passages("outputs/passages.jsonl")[0]
result = ValueCreationAnalyzer().analyze_company(company["company_name"], company["url"], company["passages"])
print(result.values["value_creation_logic"], "|", result.values["value_creation_logic_evidence"])
for item in result.evidence:                      # one entry per verified quote
    print(item.field, item.label, item.page_url, item.quote)
```

---

## The output tables

**Result tables** (`*_value_creation.csv`, `*_value_delivery.csv`, `*_value_capture.csv`, `*_value_combined.csv`) – one row per company, `Company Name, URL`, then for every field the label(s) and an `(Evidence)` column. The evidence cell holds the verified quotes, each followed by its page URL; if several labels are returned, every quote is prefixed with the label it supports:

```
Revenue Model                Subscription / membership; Licensing (per-dataset)
Revenue Model (Evidence)     Subscription / membership: "Universities pay an annual subscription" (https://acme.example/pricing) | Licensing (per-dataset): "charged per dataset licence" (https://acme.example/pricing)
```

An evidence cell of `None` means the answer is `Insufficient information` (or `Unclear`) or that no quote could be verified.

**Evidence tables** (`*_evidence.csv`, and `*_value_evidence.csv` for all three parts together) – one row per quote, convenient for filtering and for spot checks in Excel:

| Column | Meaning |
|--------|---------|
| `Company Name`, `Company URL` | the organisation |
| `Taxonomy Part` | `value creation`, `value delivery` or `value capture` |
| `Field`, `Label` | the field and the label the quote supports |
| `Quote` | the excerpt, as returned by the model and found in the text |
| `Page URL`, `Page Title` | the page the quote was found on |
| `Passage ID` | the passage in `passages.jsonl` (`text` shows the full surrounding passage) |
| `Match` | `exact` (found in the cited passage) or `other_passage` (the model cited the wrong passage; corrected) |

All CSV files are written as UTF-8 with a byte order mark, so Excel displays umlauts and other special characters correctly. The intermediate `pages.jsonl` / `passages.jsonl` are not meant for Excel: single pages and passages exceed its 32,767-character cell limit.

**What the check proves.** A quote is guaranteed to occur in the stored website text, on the stated page, at the time of the crawl. It does not prove that the quote *supports* the label – that is what the evidence tables are for when you spot-check results. Pages can change after the crawl; `pages.jsonl` keeps the text and the crawl timestamp the quotes were checked against.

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
| `ACADEMIC_CLOUD_API_KEY` | – | passage selection, taxonomy analysis |
| `ACADEMIC_CLOUD_BASE_URL` | `https://chat-ai.academiccloud.de/v1` | passage selection, taxonomy analysis |
| `ACADEMIC_CLOUD_MODEL` | `deepseek-v4-flash-0731` | passage selection, taxonomy analysis |
| `MAX_PAGES_PER_COMPANY` | `35` | crawl |
| `MAX_SELECTED_CHARS` | `40000` | selection: text per company passed to the classifier |
| `SELECTION_BATCH_CHARS` | `20000` | selection: passage text per model call |
| `SELECTION_MAX_TOKENS` | `20000` | selection: token budget per call (covers hidden reasoning) |
| `OUTPUT_DIR` | `output` | default location of all result files |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`, `USE_OLLAMA`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | – | [legacy route](#legacy-slim--summarize-route) only |

`python main.py config-info` prints the active values.

---

## Repository layout

```
.
├── main.py                       CLI entry point (crawl / select / analyze-value / run-all / …)
├── run_crawler.py                standalone stage 1
├── run_slimmer.py                legacy slim stage (see below)
├── run_summarizer.py             legacy summarize stage (see below)
├── requirements.txt
├── health_analyzer/
│   ├── cli.py                    click commands
│   ├── config.py                 settings (env / .env)
│   ├── models.py                 CompanyData, CrawlResult
│   ├── utils.py                  logging, CSV helpers
│   ├── llm.py                    Academic Cloud client + chat call with retries
│   ├── crawler.py                stage 1 – Firecrawl crawl → pages.jsonl
│   ├── passages.py               Passage, segmentation, JSONL I/O, quote lookup (PassageIndex)
│   ├── selector.py               stage 2 – passage selection → passages.jsonl
│   ├── taxonomy_base.py          stage 3 – shared TaxonomyAnalyzer, FieldSpec, prompt, quote verification, export
│   ├── analyzer_value_creation.py
│   ├── analyzer_value_delivery.py
│   ├── analyzer_value_capture.py
│   ├── taxonomy_combiner.py      run all three analyzers and merge their tables
│   ├── slimmer.py                legacy
│   └── summarizer.py             legacy
├── tests/                        offline tests (fake LLM)
├── input/                        sample input lists and test batches
└── outputs/                      sample intermediate and result tables (older runs, without page URLs)
```

---

## Extending the taxonomy

- **Change or add a characteristic:** edit the `characteristics=[…]` list of the dimension in the relevant `analyzer_value_*.py`. Labels are validated against that list automatically.
- **Add a dimension:** append a `taxonomy_dimension(...)` call to the module's dimension list. The prompt, the JSON schema, the evidence column and the CSV header are all generated from it.
- **Add a whole taxonomy part:** subclass `TaxonomyAnalyzer`, set `analysis_name`, `default_output_filename` and `fields`, and register it in `ANALYZERS` in `taxonomy_combiner.py`.

---

## Tests

The tests need no network access or API key; the language model is replaced by a scripted fake. They cover segmentation, quote lookup, the selection budget, evidence verification (corrected IDs, invented quotes, repair) and the CSV exports:

```powershell
python -m unittest discover -s tests -v
```

---

## Legacy slim / summarize route

Earlier versions condensed the crawled text with `python main.py slim` and `python main.py summarize` (OpenAI / Ollama; see `slimmer.py`, `summarizer.py`) and classified the summary. These commands still work on CSV input, and `analyze-value` still accepts a CSV with a `summarized_text` column. **Evidence from this route cannot be traced to a page**: the summary is a paraphrase, so quotes are only checked against the summary and the page URL column shows the company's start URL. The tables in `outputs/` come from this route. Use `crawl → select → analyze-value` for traceable results.

---

## Known limitations

- **Evidence is checked, not proven.** A quote is verified to exist on the cited page, but not that it supports the label. Labels without a verifiable quote are dropped; spot-check the evidence tables for important results.
- **Selection can miss passages.** The selection model decides what the classifier sees; relevant text that is not selected cannot support a label. `passages.jsonl` keeps all passages (with `selected`/`score`), so this can be inspected.
- **Only crawled text is traceable.** Text that is rendered by JavaScript, inside images, or in PDFs may not be in the crawl; Firecrawl's coverage limits what can be cited.
- **Pages change.** A page URL points to the live page; the text a quote was verified against is the stored copy in `pages.jsonl`.
- **Single-source text.** Classifications reflect what the organisation says about itself on its own website. Absence of information yields `Insufficient information`, not "No".
- **Crawling is slow by design** (45 s between companies) and depends on Firecrawl's coverage; JavaScript-heavy or login-protected sites may yield little text.
- **LLM output is not fully deterministic**, even at low temperature. Re-running a batch can change borderline labels.
- API calls to third-party services send website text; do not process content you are not allowed to share with those providers.
