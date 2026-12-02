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
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

from openai import OpenAI
from tqdm import tqdm

from .config import config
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
* Evidence line: Evidence is mandatory for every classification. Alongside each answer, give a short excerpt (max. 25 words) from the scraped text that supports the classification. The answer itself must still contain only the label(s).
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
class TaxonomyResult:
    """Analysis result for one company: identity columns plus one value per field key."""

    company_name: str
    url: str
    values: Dict[str, str] = field(default_factory=dict)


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
    """Base class: classifies companies on a list of FieldSpecs using DeepSeek v4 Flash."""

    analysis_name: str = ""               # used in log messages / progress bar
    default_output_filename: str = ""     # file name inside config.output_dir
    fields: List[FieldSpec] = []          # subclasses declare their output columns here

    GENERAL_INSTRUCTIONS: str = GENERAL_INSTRUCTIONS
    # Token budget per response. Must cover any hidden reasoning the model does before the JSON answer.
    max_tokens: int = 50000
    system_message: str = (
        "You are an expert at classifying health data intermediaries against a fixed research taxonomy. "
        "Always respond with valid JSON only."
    )

    def __init__(self, api_key: str = None):
        """Initialize the analyzer."""
        self.api_key = api_key or config.academic_cloud_api_key
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=config.academic_cloud_base_url,
        )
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
        """Create the full prompt: general instructions, field definitions, output format and input."""
        field_blocks = [
            f'### Field {i}: {spec.header} (JSON keys: "{spec.key}" and "{spec.evidence_key}")\n{spec.instruction}'
            for i, spec in enumerate(self.fields, start=1)
        ]
        json_template = ",\n".join(
            f'  "{spec.key}": "<answer for this field>",\n  "{spec.evidence_key}": "<supporting excerpt(s) or None>"'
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
            "rule above:\n"
            '- Copy 1-3 excerpts verbatim from the scraped text, each at most 25 words, separated by " | ". Do not '
            "paraphrase, summarise or add commentary. Where several labels are returned, include at least one "
            "excerpt for each label.\n"
            f"- Every answer other than {exempt_text} must be backed by at least one excerpt. An answer without "
            "an excerpt will be discarded.\n"
            f"- If the answer is {exempt_text}, return exactly: None\n"
            '- The "No extra text" rule applies to the answer keys only; excerpts belong only in the "_evidence" '
            "keys.\n\n"
            f"## Fields to classify ({len(self.fields)})\n\n"
            + "\n\n".join(field_blocks)
            + "\n\n## Output format\n"
            f"Return ONLY a JSON object with exactly these {2 * len(self.fields)} keys (each field's answer key and "
            "its evidence key). Every value is a single string.\n"
            "{\n" + json_template + "\n}\n\n"
            "## Organisation\n"
            f"{company_name}\n\n"
            "## Scraped website text\n"
            f"{scraped_text}"
        )

    # ------------------------------------------------------------------ API

    def _call_llm(self, prompt: str, max_retries: int = 3) -> Optional[str]:
        """Call DeepSeek v4 Flash API with retry logic."""
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model="deepseek-v4-flash-0731",
                    messages=[
                        {"role": "system", "content": self.system_message},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.1,
                    max_tokens=self.max_tokens,
                )
                choice = response.choices[0]
                content = choice.message.content

                if not content or not content.strip():
                    # Reasoning models can spend the whole token budget on thinking and return no content.
                    self.logger.error(
                        f"Empty response from DeepSeek (attempt {attempt + 1}): "
                        f"finish_reason={choice.finish_reason!r}, max_tokens={self.max_tokens}"
                    )
                    continue

                return content.strip()

            except Exception as e:
                self.logger.error(f"Error calling DeepSeek API (attempt {attempt + 1}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

        return None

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
    def _clean_evidence(raw: Any) -> str:
        """Normalise the evidence value: "" if missing, "None" if the model reports no evidence."""
        if raw is None:
            return ""
        if isinstance(raw, (list, tuple)):
            evidence = " | ".join(str(item).strip() for item in raw if str(item).strip())
        else:
            evidence = str(raw).strip()
        return "None" if evidence.lower() in {"none", "n/a", "na", "-"} else evidence

    @staticmethod
    def _normalise_text(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip().lower()

    def _unverified_excerpts(self, evidence: str, scraped_text: str) -> List[str]:
        """Return the excerpts in `evidence` that do not appear verbatim in the scraped text."""
        text_norm = self._normalise_text(scraped_text)
        missing = []
        for fragment in re.split(r"\s*(?:\||\.\.\.|…)\s*", evidence):
            fragment = self._normalise_text(fragment.strip().strip("\"'“”‘’„«»"))
            if len(fragment) >= 5 and fragment not in text_norm:
                missing.append(fragment)
        return missing

    def _enforce_evidence(
        self, spec: FieldSpec, value: str, evidence: str, scraped_text: str, company_name: str
    ) -> Tuple[str, str]:
        """Make evidence mandatory: an answer without a supporting excerpt falls back to the field's fallback label."""
        if value == "Unknown":  # the model omitted the field entirely
            return value, evidence

        exempt = {INSUFFICIENT, spec.fallback}
        labels = [p.strip() for p in value.split(";") if p.strip()]
        has_evidence = evidence not in ("", "None")

        if any(label not in exempt for label in labels) and not has_evidence:
            self.logger.warning(
                f"{company_name}: no evidence given for '{spec.header}' = {value!r}; using {spec.fallback!r}"
            )
            return spec.fallback, "None"

        if has_evidence:
            unverified = self._unverified_excerpts(evidence, scraped_text)
            if unverified:
                self.logger.warning(
                    f"{company_name}: evidence for '{spec.header}' not found verbatim in the scraped text: {unverified}"
                )
        elif not evidence:
            evidence = "None"
        return value, evidence

    def _parse_response(self, response: str, company_name: str, url: str, scraped_text: str = "") -> TaxonomyResult:
        """Parse the model's JSON response into a TaxonomyResult."""
        try:
            text = response.strip()
            start, end = text.find("{"), text.rfind("}")
            if start != -1 and end > start:
                text = text[start:end + 1]

            data = json.loads(text)

            values: Dict[str, str] = {}
            for spec in self.fields:
                value = self._clean_value(spec, data.get(spec.key), company_name)
                evidence = self._clean_evidence(data.get(spec.evidence_key))
                value, evidence = self._enforce_evidence(spec, value, evidence, scraped_text, company_name)
                values[spec.key] = value
                values[spec.evidence_key] = evidence
            return TaxonomyResult(company_name=company_name, url=url, values=values)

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

    def analyze_company(self, company_name: str, url: str, slimmed_text: str) -> TaxonomyResult:
        """Analyze a single company's slimmed text."""
        self.logger.info(f"Analyzing {company_name}")

        if not isinstance(slimmed_text, str) or not slimmed_text.strip() or slimmed_text.startswith("ERROR"):
            self.logger.warning(f"No valid content for {company_name}")
            return self._create_error_result(company_name, url, "No valid content")

        response = self._call_llm(self._create_analysis_prompt(company_name, slimmed_text))

        if response:
            result = self._parse_response(response, company_name, url, slimmed_text)
            self.logger.info(f"Successfully analyzed {company_name}")
            return result

        self.logger.error(f"Failed to get response for {company_name}")
        return self._create_error_result(company_name, url, "API call failed")

    def process_companies(self, slimmed_data: List[Dict[str, Any]]) -> List[TaxonomyResult]:
        """Process multiple companies."""
        results = []
        self.logger.info(f"Analyzing {len(slimmed_data)} companies")

        for company_data in tqdm(slimmed_data, desc=f"Analyzing companies ({self.analysis_name})"):
            try:
                company_name = company_data['company_name']
                url = company_data.get('url', 'Unknown')
                slimmed_text = company_data.get('summarized_text', '')

                results.append(self.analyze_company(company_name, url, slimmed_text))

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
        """Save analysis results to a CSV file."""
        if output_file is None:
            ensure_output_dir(config.output_dir)
            output_file = f"{config.output_dir}/{self.default_output_filename}"

        ensure_output_dir(os.path.dirname(output_file))

        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(self.get_csv_headers())
            for result in analysis_results:
                row = [result.company_name, result.url]
                for spec in self.fields:
                    row += [result.values.get(spec.key, "Unknown"), result.values.get(spec.evidence_key, "")]
                writer.writerow(row)

        self.logger.info(f"{self.analysis_name} analysis table saved to {output_file}")
        return output_file

    def load_slimmed_data_and_analyze(self, slimmed_csv_file: str) -> List[TaxonomyResult]:
        """Load slimmed data from CSV and analyze it."""
        df = load_from_csv(slimmed_csv_file)

        if df.empty:
            self.logger.error(f"No data loaded from {slimmed_csv_file}")
            return []

        return self.process_companies(df.to_dict('records'))


def run_analysis_pipeline(analyzer_cls: Type[TaxonomyAnalyzer], slimmed_csv_file: str, output_file: str = None) -> str:
    """Run an analyzer over a slimmed-text CSV and write its result table. Returns the output path."""
    logger = logging.getLogger(__name__)
    logger.info(f"Starting {analyzer_cls.analysis_name} analysis pipeline")

    analyzer = analyzer_cls()
    analysis_results = analyzer.load_slimmed_data_and_analyze(slimmed_csv_file)
    output_path = analyzer.save_final_table(analysis_results, output_file)

    logger.info(f"{analyzer_cls.analysis_name} analysis pipeline completed. Output: {output_path}")
    return output_path


def run_standalone(analyzer_cls: Type[TaxonomyAnalyzer], description: str) -> None:
    """Command-line entry point shared by the three analyzer modules."""
    import argparse
    import sys
    from .utils import setup_logging

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("slimmed_csv", help="CSV file containing slimmed text data")
    parser.add_argument("-o", "--output", help="Output CSV file path")
    parser.add_argument("--api-key", help="Academic Cloud API key")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    args = parser.parse_args()

    setup_logging(args.log_level)

    try:
        if args.api_key:
            config.academic_cloud_api_key = args.api_key

        output_path = run_analysis_pipeline(analyzer_cls, args.slimmed_csv, args.output)
        print(f"{analyzer_cls.analysis_name} analysis completed successfully! Output: {output_path}")

    except Exception as e:
        print(f"{analyzer_cls.analysis_name} analysis failed: {e}")
        sys.exit(1)
