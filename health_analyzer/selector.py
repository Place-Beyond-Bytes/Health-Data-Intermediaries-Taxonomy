"""Stage 2 – passage selection (replaces the old slimming and summarizing stages).

Pages are cut into passages with stable IDs (see passages.py). The model is shown numbered passages and
returns only the IDs worth keeping (with a relevance score) – it never rewrites text. Every selected passage
is therefore verbatim website text that still knows its page URL, which is what makes the classifier's
evidence traceable.

Input : pages.jsonl    (one line per crawled page, written by the crawler)
Output: passages.jsonl (one line per passage, with `selected` / `score`; document order is preserved)
"""

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Sequence

from tqdm import tqdm

from .config import config
from .llm import chat_completion, make_client
from .passages import Passage, build_company_passages, read_jsonl, write_jsonl

SELECTION_SYSTEM = (
    "You select relevant passages from scraped website text. You never rewrite text. "
    "Always respond with valid JSON only."
)

SELECTION_INSTRUCTIONS = """\
You receive passages of a website of an organisation. Each passage starts with its ID in square brackets.
Your task is to select the passages that help to classify the organisation as a health data intermediary,
i.e. passages that describe:
- services and platforms it provides, and how they work (data integration, matching, analytics, infrastructure)
- data types and categories handled, data sources and data providers, data structure, identifiability
- customers, users, partners and other participants on either side of the data exchange
- how data is accessed or shared (download, secure processing environment, federated query), governance, standards
- business model: revenue, pricing, fees, funding, who pays
- geographic scope and organisational facts (ownership, legal form)

Omit: navigation, headers and footers, cookie / legal / privacy boilerplate, careers, event and press notices,
generic marketing slogans without concrete information, login forms and contact forms.

For every passage you keep, give a relevance score: 3 = directly describes services, data, participants, access
or business model; 2 = relevant context; 1 = marginal.

Return ONLY a JSON object of this shape, with the IDs exactly as given:
{"keep": [{"id": "P01-S001", "score": 3}, {"id": "P01-S004", "score": 2}]}
If no passage is relevant, return {"keep": []}.
"""


class PassageSelector:
    """Selects, per company, the passages that are passed on to the taxonomy classifiers."""

    def __init__(self, api_key: Optional[str] = None, client: Any = None):
        self.logger = logging.getLogger(__name__)
        self.client = client or make_client(api_key)

    # ------------------------------------------------------------------ selection of one company

    @staticmethod
    def _batches(passages: Sequence[Passage], max_chars: int) -> List[List[Passage]]:
        batches: List[List[Passage]] = []
        current: List[Passage] = []
        size = 0
        for passage in passages:
            length = len(passage.text) + len(passage.passage_id) + 4
            if current and size + length > max_chars:
                batches.append(current)
                current, size = [], 0
            current.append(passage)
            size += length
        if current:
            batches.append(current)
        return batches

    @staticmethod
    def _parse_keep(response: str, valid_ids: set) -> Optional[Dict[str, int]]:
        """Parse {"keep": [...]} into {id: score}. Returns None if the response is not usable."""
        start, end = response.find("{"), response.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            data = json.loads(response[start:end + 1])
        except json.JSONDecodeError:
            return None
        keep = data.get("keep") if isinstance(data, dict) else None
        if not isinstance(keep, list):
            return None

        scores: Dict[str, int] = {}
        for item in keep:
            if isinstance(item, dict):
                pid, score = str(item.get("id", "")).strip(), item.get("score", 2)
            else:
                pid, score = str(item).strip(), 2
            if pid not in valid_ids:
                continue
            try:
                score = max(1, min(3, int(score)))
            except (TypeError, ValueError):
                score = 2
            scores[pid] = max(score, scores.get(pid, 0))
        return scores

    def select_company(self, passages: List[Passage]) -> List[Passage]:
        """Set `selected` and `score` on the passages (in place) and return the selected ones in document order."""
        scores: Dict[str, int] = {}

        for batch in self._batches(passages, config.selection_batch_chars):
            prompt = (
                SELECTION_INSTRUCTIONS
                + "\n## Passages\n\n"
                + "\n\n".join(f"[{p.passage_id}] {p.text}" for p in batch)
            )
            response = chat_completion(
                self.client, prompt, SELECTION_SYSTEM, config.selection_max_tokens, logger=self.logger
            )
            parsed = self._parse_keep(response, {p.passage_id for p in batch}) if response else None

            if parsed is None:
                # An unusable answer must not make a part of the website silently disappear: keep the batch.
                self.logger.warning(
                    f"{batch[0].company_name}: selection failed for {len(batch)} passages "
                    f"({batch[0].passage_id}..{batch[-1].passage_id}); keeping all of them"
                )
                parsed = {p.passage_id: 1 for p in batch}
            scores.update(parsed)
            time.sleep(1)

        for passage in passages:
            passage.score = scores.get(passage.passage_id, 0)
            passage.selected = passage.score > 0

        self._apply_budget(passages, config.max_selected_chars)
        return [p for p in passages if p.selected]

    def _apply_budget(self, passages: List[Passage], max_chars: int) -> None:
        """Keep the most relevant passages until max_chars is used up (ties: earlier in the document wins)."""
        selected = [(i, p) for i, p in enumerate(passages) if p.selected]
        total = sum(len(p.text) for _, p in selected)
        if total <= max_chars:
            return

        used = 0
        for _, passage in sorted(selected, key=lambda item: (-item[1].score, item[0])):
            if used + len(passage.text) <= max_chars:
                used += len(passage.text)
            else:
                passage.selected = False
        self.logger.info(f"{passages[0].company_name}: selection trimmed from {total} to {used} characters")

    # ------------------------------------------------------------------ whole file

    def process(self, pages_jsonl: str, output_file: str) -> str:
        """Segment and select every company of a pages.jsonl and write passages.jsonl (one company at a time)."""
        companies: Dict[str, Dict[str, Any]] = {}
        for record in read_jsonl(pages_jsonl):
            entry = companies.setdefault(
                record["company_name"],
                {"url": record.get("url", ""), "pages": [], "error": record.get("error")},
            )
            if record.get("page_url") and (record.get("markdown") or "").strip():
                entry["pages"].append(record)

        write_jsonl(output_file, [])  # start with an empty file; companies are appended as they finish
        for name, entry in tqdm(companies.items(), desc="Selecting passages"):
            passages = build_company_passages(name, entry["url"], entry["pages"])
            selected: List[Passage] = []
            if passages:
                selected = self.select_company(passages)
            else:
                self.logger.warning(f"{name}: no passages ({entry['error'] or 'no page text'})")

            self.logger.info(
                f"{name}: {len(passages)} passages, {len(selected)} selected "
                f"({sum(len(p.text) for p in passages)} -> {sum(len(p.text) for p in selected)} chars)"
            )
            records = [p.to_record() for p in passages] or [
                {"company_name": name, "company_url": entry["url"], "passage_id": "", "page_url": "", "text": ""}
            ]
            write_jsonl(output_file, records, append=True)

        return output_file


def run_selection_pipeline(pages_jsonl: str, output_file: Optional[str] = None, api_key: Optional[str] = None) -> str:
    """Run the passage selection on a pages.jsonl. Returns the path of the passages.jsonl."""
    if output_file is None:
        output_file = os.path.join(config.output_dir, config.passages_jsonl_filename)
    selector = PassageSelector(api_key=api_key)
    path = selector.process(pages_jsonl, output_file)
    logging.getLogger(__name__).info(f"Passages saved to {path}")
    return path


if __name__ == "__main__":
    import argparse
    import sys

    from .utils import setup_logging

    parser = argparse.ArgumentParser(description="Select the relevant passages of crawled pages")
    parser.add_argument("pages_jsonl", help="pages.jsonl written by the crawler")
    parser.add_argument("-o", "--output", help="Output passages.jsonl path")
    parser.add_argument("--api-key", help="Academic Cloud API key")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    args = parser.parse_args()
    setup_logging(args.log_level)

    try:
        print(f"Passages saved to: {run_selection_pipeline(args.pages_jsonl, args.output, args.api_key)}")
    except Exception as e:
        print(f"Selection failed: {e}")
        sys.exit(1)
