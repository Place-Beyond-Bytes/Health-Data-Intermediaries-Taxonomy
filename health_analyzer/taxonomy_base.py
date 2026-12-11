"""Shared building blocks for the Value Creation / Value Delivery / Value Capture taxonomy analyzers.

Each analyzer (analyzer_value_creation.py, analyzer_value_delivery.py, analyzer_value_capture.py)
is a thin subclass of TaxonomyAnalyzer that only declares its list of fields. Everything else
(General Instructions, prompt layout, API call, parsing, CSV export) lives here so the three
analyzers cannot drift apart.
"""

import csv
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union

from tqdm import tqdm

from .config import config
from .llm import chat_completion, make_client
from .passages import Passage, PassageIndex, load_company_passages, render_passages
from .utils import load_from_csv, ensure_output_dir

INSUFFICIENT = "Insufficient information"

GENERAL_INSTRUCTIONS = """\
* Input: You receive the name of an organisation and text scraped from its website. You are classifying health data intermediaries, i.e., organisational actors whose core role is to connect distinct providers and users of health-related data by enabling or coordinating their sharing, access, or joint use, including the arrangements needed to make those data usable and govern their access, protection, and permitted uses.
* Evidence: Base every decision only on the scraped text. Do not use prior knowledge about the organisation, its sector, or what similar organisations usually do. Assign a characteristic only if the text explicitly supports it.
* Absence of evidence: Do not infer a characteristic from what the text does not mention. Characteristics that describe an absence or a zero value (Raw pass-through, Proprietary / non-standardised, None (flat), Free at point of access) require an explicit statement in the text. For example, a missing price list means "Insufficient information", not "Free at point of access".
* Labels: Use only the characteristics listed for the dimension and write them exactly as shown (same wording, capitalisation and punctuation), so outputs can be aggregated and clustered. Do not paraphrase, translate, shorten or invent labels.
* Multiple labels: Where several characteristics may apply, return all supported labels separated by a semicolon and a space ("; "), in the order in which they are listed. Where the prompt says to select one, return exactly one label.
* Insufficient evidence: If the scraped text does not allow a decision, return exactly: Insufficient information
* No extra text: Return only the label(s), without explanation, numbering, quotation marks or formatting.
* Evidence line: Evidence is mandatory for every classification. For every returned label, give a short excerpt (max. 25 words) copied verbatim from the scraped text, together with the ID of the passage it comes from. The answer itself must still contain only the label(s).
"""


@dataclass
class FieldSpec:
    """One column of an analyzer's output table, together with the prompt text that produces it."""

    key: str                                  # JSON key the model must return
    header: str                               # CSV column header
    instruction: str                          # prompt text for this field
    allowed: Optional[Tuple[str, ...]] = None  # exact labels the model may return (None = not validated)
    single: bool = False                      # True if exactly one label is expected
    fallback: str = INSUFFICIENT              # label used when an answer comes without supporting evidence

    @property
    def evidence_key(self) -> str:
        """JSON key of the companion evidence value."""
        return f"{self.key}_evidence"

    @property
    def evidence_header(self) -> str:
        """CSV header of the companion evidence column."""
        return f"{self.header} (Evidence)"


@dataclass
class EvidenceItem:
    """One verified quote that supports one label of one field, with the page it was found on."""

    field: str                 # CSV header of the field
    label: str                 # the label the quote supports
    quote: str                 # excerpt as returned by the model
    passage_id: str = ""       # passage the quote was found in (corrected if the model cited the wrong one)
    page_url: str = ""
    page_title: str = ""
    match_type: str = "not_found"  # "exact" | "other_passage" | "not_found"


@dataclass
class TaxonomyResult:
    """Analysis result for one company: identity columns, one value per field key, and the evidence items."""

    company_name: str
    url: str
    values: Dict[str, str] = field(default_factory=dict)
    evidence: List[EvidenceItem] = field(default_factory=list)


EVIDENCE_TABLE_HEADERS = [
    "Company Name", "Company URL", "Taxonomy Part", "Field", "Label", "Quote", "Page URL", "Page Title", "Passage ID", "Match",
]


def evidence_table_path(table_path: str) -> str:
    """Path of the evidence table that belongs to a result table: "x.csv" -> "x_evidence.csv"."""
    root, ext = os.path.splitext(table_path)
    return f"{root}_evidence{ext or '.csv'}"


def taxonomy_dimension(
    key: str,
    header: str,
    name: str,
    focus: str,
    characteristics: Sequence[Tuple[str, str]],
    multi: bool = True,
    extra: str = "",
) -> FieldSpec:
    """Build a FieldSpec for one taxonomy dimension using the common prompt wording.

    Args:
        key: JSON key / result field name.
        header: CSV column header.
        name: dimension name as quoted in the prompt.
        focus: what the dimension is about (completes "Focus on ...").
        characteristics: (label, description) pairs, in the order they must be listed.
        multi: True if several labels may apply, False if exactly one must be selected.
        extra: dimension-specific rule inserted before the "insufficient information" sentence.
    """
    selection = (
        "One or more characteristics may apply; assign every characteristic that is supported by the evidence."
        if multi
        else "Select exactly one characteristic."
    )
    sentences = [
        f'Classify the data intermediary on the taxonomy dimension "{name}" by identifying the characteristic(s) that best fit.',
        f"Focus on {focus}.",
        selection,
        "Assign a characteristic only if it is explicitly supported by the scraped text, "
        "and use only the characteristics listed below, written exactly as shown.",
    ]
    if extra:
        sentences.append(extra)
    sentences.append(f'If the scraped text is insufficient to decide, return "{INSUFFICIENT}".')

    lines = [" ".join(sentences), "Characteristics:"]
    for i, (label, description) in enumerate(characteristics, start=1):
        lines.append(f"{i}. {label} – {description}")
    lines.append(
        'Output: the matching label(s), separated by "; ", or "Insufficient information".'
        if multi
        else f'Output: exactly one label, or "{INSUFFICIENT}".'
    )

    return FieldSpec(
        key=key,
        header=header,
        instruction="\n".join(lines),
        allowed=tuple(label for label, _ in characteristics),
        single=not multi,
    )


class TaxonomyAnalyzer:
    """Base class: classifies companies on a list of FieldSpecs using DeepSeek v4 Flash.

    Every returned label has to be backed by a verbatim quote that is found in one of the website passages the
    model was shown; the quote's page URL is part of the result.
    """

    analysis_name: str = ""               # used in log messages / progress bar
    default_output_filename: str = ""     # file name inside config.output_dir
    fields: List[FieldSpec] = []          # subclasses declare their output columns here

    GENERAL_INSTRUCTIONS: str = GENERAL_INSTRUCTIONS
    # Token budget per response. Must cover any hidden reasoning the model does before the JSON answer.
    max_tokens: int = 50000
    # Quotes that cannot be found in the text get one repair attempt (batched into a single call per company).
    repair_evidence: bool = True
    max_repairs: int = 15
    system_message: str = (
        "You are an expert at classifying health data intermediaries against a fixed research taxonomy. "
        "Always respond with valid JSON only."
    )

    def __init__(self, api_key: str = None, client: Any = None):
        """Initialize the analyzer."""
        self.api_key = api_key or config.academic_cloud_api_key
        self.client = client or make_client(self.api_key)
        self.logger = logging.getLogger(__name__)

    # ------------------------------------------------------------------ prompt

    @classmethod
    def get_csv_headers(cls) -> List[str]:
        """CSV headers: identity columns, then each field followed by its evidence column."""
        headers = ["Company Name", "URL"]
        for spec in cls.fields:
            headers += [spec.header, spec.evidence_header]
        return headers

    def _create_analysis_prompt(self, company_name: str, scraped_text: str) -> str:
        """Create the full prompt: general instructions, field definitions, output format and input.

        `scraped_text` is the passage text as produced by render_passages (page headers, "[ID] text" passages).
        """
        field_blocks = [
            f'### Field {i}: {spec.header} (JSON keys: "{spec.key}" and "{spec.evidence_key}")\n{spec.instruction}'
            for i, spec in enumerate(self.fields, start=1)
        ]
        json_template = ",\n".join(
            f'  "{spec.key}": "<answer for this field>",\n'
            f'  "{spec.evidence_key}": [{{"label": "<one returned label>", "passage_id": "<passage ID>", "quote": "<verbatim excerpt>"}}]'
            for spec in self.fields
        )
        exempt = list(dict.fromkeys([INSUFFICIENT] + [spec.fallback for spec in self.fields]))
        exempt_text = " or ".join(f'"{label}"' for label in exempt)

        return (
            "You are an expert analyst of health data intermediaries. Classify the organisation below on "
            f"exactly {len(self.fields)} fields.\n\n"
            "## General instructions\n"
            f"{self.GENERAL_INSTRUCTIONS}\n\n"
            "## Evidence output (mandatory for every field)\n"
            'Every field has a companion "_evidence" key that must always be filled, following the "Evidence line" '
            "rule above. Its value is a JSON list of objects with the keys \"label\", \"passage_id\" and \"quote\":\n"
            '- "quote": copy an excerpt verbatim from the cited passage, at most 25 words. Do not paraphrase, '
            "translate, summarise or add commentary. Use \"...\" between parts of one passage that are not adjacent.\n"
            '- "passage_id": the ID in square brackets in front of the passage the quote is copied from, e.g. "P01-S004".\n'
            '- "label": the returned label the quote supports. Give at least one object for every returned label '
            "(up to 3 per label).\n"
            f"- Every answer other than {exempt_text} must be backed by such evidence. A label without a quote "
            "that can be found in the cited passage will be discarded.\n"
            f"- If the answer is {exempt_text}, return an empty list: []\n"
            '- The "No extra text" rule applies to the answer keys only; evidence belongs only in the "_evidence" '
            "keys.\n\n"
            f"## Fields to classify ({len(self.fields)})\n\n"
            + "\n\n".join(field_blocks)
            + "\n\n## Output format\n"
            f"Return ONLY a JSON object with exactly these {2 * len(self.fields)} keys (each field's answer key and "
            "its evidence key). Answer values are single strings, evidence values are lists.\n"
            "{\n" + json_template + "\n}\n\n"
            "## Organisation\n"
            f"{company_name}\n\n"
            "## Scraped website text\n"
            "The text consists of passages grouped by the page they come from. Each passage starts with its ID in "
            "square brackets.\n\n"
            f"{scraped_text}"
        )

    # ------------------------------------------------------------------ API

    def _call_llm(self, prompt: str, max_retries: int = 3, max_tokens: Optional[int] = None) -> Optional[str]:
        """Call the DeepSeek model with retry logic."""
        return chat_completion(
            self.client, prompt, self.system_message, max_tokens or self.max_tokens, max_retries, self.logger
        )

    # ------------------------------------------------------------------ parsing

    def _clean_value(self, spec: FieldSpec, raw: Any, company_name: str) -> str:
        """Normalise one model answer to the "label; label" format and warn about off-taxonomy labels."""
        if raw is None:
            return "Unknown"
        if isinstance(raw, (list, tuple)):
            value = "; ".join(str(item).strip() for item in raw)
        else:
            value = str(raw).strip()

        if spec.allowed is None or not value:
            return value

        parts = [p.strip() for p in value.split(";") if p.strip()]
        known = set(spec.allowed) | {INSUFFICIENT}
        unexpected = [p for p in parts if p not in known]

        if unexpected:
            self.logger.warning(f"{company_name}: unexpected label(s) for '{spec.header}': {unexpected}")
            return value

        # Labels must appear in the order in which they are listed in the taxonomy.
        order = {label: i for i, label in enumerate(spec.allowed)}
        parts = sorted(dict.fromkeys(parts), key=lambda p: order.get(p, len(order)))
        if spec.single and len(parts) > 1:
            self.logger.warning(f"{company_name}: expected one label for '{spec.header}', got {parts}")
        return "; ".join(parts)

    @staticmethod
    def _parse_evidence_items(spec: FieldSpec, raw: Any) -> List[EvidenceItem]:
        """Turn the model's evidence value into EvidenceItems (not yet verified).

        Accepts the requested list of {label, passage_id, quote} objects and, leniently, a plain string
        (quotes separated by " | ") or a list of strings; those carry no label and no passage ID.
        """
        none_values = {"", "none", "n/a", "na", "-"}
        if raw is None:
            return []
        if isinstance(raw, dict):
            raw = [raw]
        elif isinstance(raw, str):
            raw = [] if raw.strip().lower() in none_values else [part for part in raw.split(" | ")]

        items: List[EvidenceItem] = []
        for entry in raw:
            if isinstance(entry, dict):
                quote = str(entry.get("quote") or entry.get("excerpt") or "")
                label = str(entry.get("label") or "").strip()
                passage_id = str(entry.get("passage_id") or entry.get("id") or "").strip().strip("[] ")
            else:
                quote, label, passage_id = str(entry), "", ""
            quote = quote.strip().strip("\"'“”‘’„«»").strip()
            if quote.lower() in none_values:
                continue
            items.append(EvidenceItem(field=spec.header, label=label, quote=quote, passage_id=passage_id))
        return items

    @staticmethod
    def _verify_items(items: List[EvidenceItem], index: PassageIndex) -> None:
        """Locate every quote in the passages and record page URL and match type."""
        for item in items:
            passage, match_type = index.locate(item.quote, item.passage_id)
            item.match_type = match_type
            if passage is not None:
                item.passage_id = passage.passage_id
                item.page_url = passage.page_url
                item.page_title = passage.page_title

    @staticmethod
    def _assign_labels(items: List[EvidenceItem], labels: List[str]) -> None:
        """An item whose label is missing or not among the returned labels gets the field's only label, if
        there is just one; otherwise it stays unassigned (label "") and supports nothing."""
        for item in items:
            if item.label not in labels:
                item.label = labels[0] if len(labels) == 1 else ""

    def _repair_evidence(self, staged: List[Tuple[FieldSpec, str, List[EvidenceItem]]], index: PassageIndex,
                         company_name: str) -> None:
        """One batched call: for quotes that could not be found, ask for a verbatim excerpt of the cited passage."""
        if not self.repair_evidence:
            return
        tasks: List[Tuple[FieldSpec, EvidenceItem]] = [
            (spec, item)
            for spec, _, items in staged
            for item in items
            if item.match_type == "not_found" and item.label and item.passage_id in index.by_id
        ][: self.max_repairs]
        if not tasks:
            return

        blocks = [
            f"### Task {n}\nDimension: {spec.header}\nLabel: {item.label}\n"
            f"Passage [{item.passage_id}]: {index.by_id[item.passage_id].text}"
            for n, (spec, item) in enumerate(tasks, start=1)
        ]
        prompt = (
            "For every task below, copy ONE short excerpt (max. 25 words) from the given passage that supports the "
            "stated label for the stated taxonomy dimension. Copy it exactly as written; do not change, translate or "
            "shorten words. If the passage does not support the label, use null.\n"
            'Return ONLY JSON: {"results": [{"task_id": 1, "quote": "<excerpt or null>"}]}\n\n' + "\n\n".join(blocks)
        )
        response = self._call_llm(prompt, max_tokens=self.max_tokens)
        if not response:
            return
        try:
            start, end = response.find("{"), response.rfind("}")
            results = json.loads(response[start:end + 1]).get("results", [])
        except (json.JSONDecodeError, AttributeError):
            self.logger.warning(f"{company_name}: could not parse the evidence repair response")
            return

        repaired = 0
        for entry in results:
            try:
                spec, item = tasks[int(entry["task_id"]) - 1]
            except (KeyError, ValueError, TypeError, IndexError):
                continue
            quote = entry.get("quote")
            if not quote:
                continue
            candidate = EvidenceItem(field=item.field, label=item.label, quote=str(quote).strip(), passage_id=item.passage_id)
            self._verify_items([candidate], index)
            if candidate.match_type != "not_found":
                item.__dict__.update(candidate.__dict__)
                repaired += 1
        self.logger.info(f"{company_name}: repaired {repaired}/{len(tasks)} unverifiable quotes")

    def _enforce_evidence(
        self, spec: FieldSpec, value: str, items: List[EvidenceItem], company_name: str
    ) -> Tuple[str, List[EvidenceItem]]:
        """Make evidence mandatory and verified.

        A label stays only if at least one of its quotes was found in the website text. Labels without such a
        quote are dropped; if none is left, the field's fallback label is used instead.
        """
        if value == "Unknown":  # the model omitted the field entirely
            return value, []

        exempt = {INSUFFICIENT, spec.fallback}
        labels = [p.strip() for p in value.split(";") if p.strip()]
        verified = [i for i in items if i.match_type != "not_found"]

        for item in items:
            if item.match_type == "not_found":
                self.logger.warning(
                    f"{company_name}: quote for '{spec.header}' not found in the website text: {item.quote!r}"
                )

        kept: List[str] = []
        for label in labels:
            if label in exempt or any(i.label == label for i in verified):
                kept.append(label)
            else:
                self.logger.warning(f"{company_name}: no verifiable evidence for '{spec.header}' = {label!r}; label dropped")

        if not kept:
            return spec.fallback, []

        final: List[EvidenceItem] = []
        seen = set()
        for item in verified:
            key = (item.label, item.quote, item.page_url)
            if item.label in kept and key not in seen:
                seen.add(key)
                final.append(item)
        return "; ".join(kept), final

    @staticmethod
    def _format_evidence(items: List[EvidenceItem]) -> str:
        """Evidence cell of the wide table: "quote" (page url) | ...; prefixed with the label if several labels."""
        if not items:
            return "None"
        multi = len({i.label for i in items}) > 1
        parts = []
        for item in items:
            text = f'"{item.quote}" ({item.page_url})'
            parts.append(f"{item.label}: {text}" if multi else text)
        return " | ".join(parts)

    def _parse_response(self, response: str, company_name: str, url: str, index: Optional[PassageIndex] = None) -> TaxonomyResult:
        """Parse the model's JSON response into a TaxonomyResult."""
        index = index or PassageIndex([])
        try:
            text = response.strip()
            start, end = text.find("{"), text.rfind("}")
            if start != -1 and end > start:
                text = text[start:end + 1]

            data = json.loads(text)

            # 1) parse answers and evidence, locate every quote in the text
            staged: List[Tuple[FieldSpec, str, List[EvidenceItem]]] = []
            for spec in self.fields:
                value = self._clean_value(spec, data.get(spec.key), company_name)
                items = self._parse_evidence_items(spec, data.get(spec.evidence_key))
                self._verify_items(items, index)
                labels = [p.strip() for p in value.split(";") if p.strip() and p.strip() not in {INSUFFICIENT, spec.fallback}]
                self._assign_labels(items, labels)
                staged.append((spec, value, items))

            # 2) one attempt to fix quotes that are not in the text
            self._repair_evidence(staged, index, company_name)

            # 3) keep only labels with verified evidence
            values: Dict[str, str] = {}
            evidence: List[EvidenceItem] = []
            for spec, value, items in staged:
                value, kept_items = self._enforce_evidence(spec, value, items, company_name)
                values[spec.key] = value
                values[spec.evidence_key] = self._format_evidence(kept_items)
                evidence.extend(kept_items)
            return TaxonomyResult(company_name=company_name, url=url, values=values, evidence=evidence)

        except json.JSONDecodeError as e:
            self.logger.error(f"Failed to parse JSON response for {company_name}: {e}")
            self.logger.error(f"Response was: {response}")
            return self._create_error_result(company_name, url, "JSON parsing error")

        except Exception as e:
            self.logger.error(f"Error parsing response for {company_name}: {e}")
            return self._create_error_result(company_name, url, str(e))

    def _create_error_result(self, company_name: str, url: str, error_msg: str) -> TaxonomyResult:
        """Create a result with error information (written to the first field; the rest is 'Unknown')."""
        values = {}
        for spec in self.fields:
            values[spec.key] = "Unknown"
            values[spec.evidence_key] = ""
        values[self.fields[0].key] = f"ERROR: {error_msg}"
        return TaxonomyResult(company_name=company_name, url=url, values=values)

    # ------------------------------------------------------------------ pipeline

    @staticmethod
    def _as_passages(company_name: str, url: str, content: Union[str, Sequence[Passage], None]) -> List[Passage]:
        """Website content as passages. A plain string (e.g. the text of the legacy summarize stage) becomes a
        single passage that points to the company URL."""
        if content is None:
            return []
        if isinstance(content, str):
            if not content.strip() or content.startswith("ERROR"):
                return []
            return [Passage(passage_id="P00-S000", company_name=company_name, company_url=url, page_url=url, text=content)]
        return list(content)

    def analyze_company(self, company_name: str, url: str, content: Union[str, Sequence[Passage], None]) -> TaxonomyResult:
        """Analyze a single company. `content` is a list of Passages (or plain text)."""
        self.logger.info(f"Analyzing {company_name}")

        passages = self._as_passages(company_name, url, content)
        if not passages:
            self.logger.warning(f"No valid content for {company_name}")
            return self._create_error_result(company_name, url, "No valid content")

        response = self._call_llm(self._create_analysis_prompt(company_name, render_passages(passages)))

        if response:
            result = self._parse_response(response, company_name, url, PassageIndex(passages))
            self.logger.info(f"Successfully analyzed {company_name}")
            return result

        self.logger.error(f"Failed to get response for {company_name}")
        return self._create_error_result(company_name, url, "API call failed")

    def process_companies(self, company_records: List[Dict[str, Any]]) -> List[TaxonomyResult]:
        """Process multiple companies. Each record has company_name, url and either `passages` (list of
        Passage) or `summarized_text` / `slimmed_text` (plain text)."""
        results = []
        self.logger.info(f"Analyzing {len(company_records)} companies")

        for company_data in tqdm(company_records, desc=f"Analyzing companies ({self.analysis_name})"):
            try:
                company_name = company_data['company_name']
                url = company_data.get('url', 'Unknown')
                content = company_data.get('passages')
                if content is None:
                    content = company_data.get('summarized_text') or company_data.get('slimmed_text') or ''

                results.append(self.analyze_company(company_name, url, content))

                time.sleep(1)  # delay between API calls

            except Exception as e:
                self.logger.error(f"Error processing company {company_data.get('company_name', 'unknown')}: {e}")
                results.append(self._create_error_result(
                    company_data.get('company_name', 'Unknown'),
                    company_data.get('url', 'Unknown'),
                    str(e),
                ))

        self.logger.info(f"Analysis completed for {len(results)} companies")
        return results

    def save_final_table(self, analysis_results: List[TaxonomyResult], output_file: str = None) -> str:
        """Save the wide result table (one row per company) to a CSV file."""
        if output_file is None:
            ensure_output_dir(config.output_dir)
            output_file = f"{config.output_dir}/{self.default_output_filename}"

        ensure_output_dir(os.path.dirname(os.path.abspath(output_file)))

        # utf-8-sig: Excel only displays umlauts etc. correctly if the file starts with a byte order mark.
        with open(output_file, 'w', newline='', encoding='utf-8-sig') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(self.get_csv_headers())
            for result in analysis_results:
                row = [result.company_name, result.url]
                for spec in self.fields:
                    row += [result.values.get(spec.key, "Unknown"), result.values.get(spec.evidence_key, "")]
                writer.writerow(row)

        self.logger.info(f"{self.analysis_name} analysis table saved to {output_file}")
        return output_file

    def save_evidence_table(self, analysis_results: List[TaxonomyResult], output_file: str) -> str:
        """Save the long evidence table (one row per quote: field, label, quote, page URL) to a CSV file."""
        ensure_output_dir(os.path.dirname(os.path.abspath(output_file)))

        with open(output_file, 'w', newline='', encoding='utf-8-sig') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(EVIDENCE_TABLE_HEADERS)
            for result in analysis_results:
                for item in result.evidence:
                    writer.writerow([
                        result.company_name, result.url, self.analysis_name, item.field, item.label,
                        item.quote, item.page_url, item.page_title, item.passage_id, item.match_type,
                    ])

        self.logger.info(f"{self.analysis_name} evidence table saved to {output_file}")
        return output_file

    def load_slimmed_data_and_analyze(self, input_file: str) -> List[TaxonomyResult]:
        """Load the classifier input and analyze it.

        `input_file` is a passages.jsonl (selected passages of the selection stage) or, for older runs, a CSV
        with a `summarized_text` column.
        """
        if input_file.lower().endswith(".jsonl"):
            records = load_company_passages(input_file, selected_only=True)
        else:
            df = load_from_csv(input_file)
            records = df.to_dict('records') if not df.empty else []

        if not records:
            self.logger.error(f"No data loaded from {input_file}")
            return []

        return self.process_companies(records)


def run_analysis_pipeline(analyzer_cls: Type[TaxonomyAnalyzer], input_file: str, output_file: str = None) -> str:
    """Run an analyzer over a passages.jsonl (or a legacy summarized-text CSV).

    Writes the wide result table and, next to it, the evidence table ("<name>_evidence.csv").
    Returns the path of the result table.
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Starting {analyzer_cls.analysis_name} analysis pipeline")

    analyzer = analyzer_cls()
    analysis_results = analyzer.load_slimmed_data_and_analyze(input_file)
    output_path = analyzer.save_final_table(analysis_results, output_file)
    analyzer.save_evidence_table(analysis_results, evidence_table_path(output_path))

    logger.info(f"{analyzer_cls.analysis_name} analysis pipeline completed. Output: {output_path}")
    return output_path


def run_standalone(analyzer_cls: Type[TaxonomyAnalyzer], description: str) -> None:
    """Command-line entry point shared by the three analyzer modules."""
    import argparse
    import sys
    from .utils import setup_logging

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("input_file", help="passages.jsonl from the selection stage (or a CSV with a summarized_text column)")
    parser.add_argument("-o", "--output", help="Output CSV file path")
    parser.add_argument("--api-key", help="Academic Cloud API key")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    args = parser.parse_args()

    setup_logging(args.log_level)

    try:
        if args.api_key:
            config.academic_cloud_api_key = args.api_key

        output_path = run_analysis_pipeline(analyzer_cls, args.input_file, args.output)
        print(f"{analyzer_cls.analysis_name} analysis completed successfully! Output: {output_path}")

    except Exception as e:
        print(f"{analyzer_cls.analysis_name} analysis failed: {e}")
        sys.exit(1)
