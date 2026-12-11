"""Passages: the unit of evidence.

A crawled page is cut into passages. Every passage has a stable ID (e.g. "P03-S012") and remembers the page it
came from, so any quote the classifier returns can be traced back to a page URL. This module holds

* the `Passage` record and its JSONL (de)serialisation,
* the segmentation of page markdown into passages,
* `PassageIndex`, which checks that a quote really occurs in a passage, and
* `render_passages`, which formats passages for the classification prompt.

The text of a passage is what the models see, and quotes are verified against exactly that text.
"""

import json
import os
import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------------------------- data model


@dataclass
class Passage:
    """One citable piece of a crawled page."""

    passage_id: str            # unique within a company, e.g. "P03-S012"
    company_name: str
    company_url: str
    page_url: str              # page the passage was taken from
    page_title: str = ""
    heading: str = ""          # heading path above the passage, e.g. "Platform > Data access"
    text: str = ""
    selected: bool = False     # chosen by the selection stage as input for the classifier
    score: int = 0             # relevance given by the selection stage (3 = most relevant)

    def to_record(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: Dict[str, Any]) -> "Passage":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in record.items() if k in known})


# ---------------------------------------------------------------------------------------------- JSONL I/O


def write_jsonl(path: str, records: Iterable[Dict[str, Any]], append: bool = False) -> None:
    """Write dicts as JSON lines (UTF-8)."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """Read a JSON-lines file. Blank lines are ignored."""
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_company_passages(path: str, selected_only: bool = True) -> List[Dict[str, Any]]:
    """Load a passages JSONL grouped by company, in file order.

    Returns [{"company_name", "url", "passages": [Passage, ...]}, ...]. A company that has no passage (empty
    crawl, nothing selected) is still returned, with an empty list, so that it shows up in the result tables.
    """
    companies: Dict[str, Dict[str, Any]] = {}
    for record in read_jsonl(path):
        name = record.get("company_name", "Unknown")
        entry = companies.setdefault(name, {"company_name": name, "url": record.get("company_url", ""), "passages": []})
        if not record.get("passage_id"):
            continue  # placeholder record of a company without any passage
        passage = Passage.from_record(record)
        if passage.selected or not selected_only:
            entry["passages"].append(passage)
    return list(companies.values())


# ---------------------------------------------------------------------------------------------- segmentation

_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]*)\]\(\s*<?[^)\s]*>?(?:\s+\"[^\"]*\")?\s*\)")
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*\S)\s*$")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n")

MIN_PASSAGE_CHARS = 300   # a heading starts a new passage only if the current one has at least this size
MAX_PASSAGE_CHARS = 2000  # passages are never longer than this
MIN_KEEP_CHARS = 20       # fragments with less normalised text (menu items, "Home") are dropped


def clean_markdown(markdown: str) -> str:
    """Light cleaning that keeps the structure: images removed, links reduced to their text, blank lines tidied.

    Unlike the old whitespace-collapsing clean-up this keeps line breaks and headings, which is what makes
    sensible passage boundaries possible.
    """
    text = (markdown or "").replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = _IMAGE_RE.sub("", text)
    text = _LINK_RE.sub(r"\1", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def normalize_for_match(text: str) -> str:
    """Matching form of a text: NFKC, case-folded, everything except letters and digits collapsed to one space.
    Makes quote matching insensitive to markdown markers, punctuation, quote styles and whitespace."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    return re.sub(r"[\W_]+", " ", text).strip()


def _split_long_block(block: str, max_chars: int) -> List[str]:
    """Split a block longer than max_chars at line / sentence boundaries (hard cut as a last resort)."""
    pieces: List[str] = []
    current = ""
    for unit in _SENTENCE_RE.split(block):
        unit = unit.strip()
        if not unit:
            continue
        while len(unit) > max_chars:  # a single run-on "sentence"
            if current:
                pieces.append(current)
                current = ""
            pieces.append(unit[:max_chars])
            unit = unit[max_chars:]
        if current and len(current) + 1 + len(unit) > max_chars:
            pieces.append(current)
            current = unit
        else:
            current = f"{current} {unit}".strip()
    if current:
        pieces.append(current)
    return pieces


def segment_markdown(
    markdown: str,
    min_chars: int = MIN_PASSAGE_CHARS,
    max_chars: int = MAX_PASSAGE_CHARS,
    seen: Optional[Set[str]] = None,
) -> List[Tuple[str, str]]:
    """Cut page markdown into (heading_path, text) passages of at most max_chars.

    Blocks (separated by blank lines) are accumulated until the size limit is reached; a heading closes the
    current passage once it has at least min_chars.

    `seen` is a set of normalised blocks that were already used (earlier pages of the same company). Blocks in
    it are skipped, which removes menus, footers and cookie notices that repeat on every page; new blocks are
    added to it. Short blocks that are not headings (menu items, "Home") are dropped.
    """
    cleaned = clean_markdown(markdown)
    if not cleaned:
        return []

    passages: List[Tuple[str, str]] = []
    current: List[str] = []
    current_len = 0
    current_heading = ""
    stack: Dict[int, str] = {}

    def flush() -> None:
        nonlocal current, current_len
        if current:
            passages.append((current_heading, "\n\n".join(current)))
        current, current_len = [], 0

    for block in re.split(r"\n\s*\n", cleaned):
        block = block.strip()
        if not block:
            continue

        heading_match = _HEADING_RE.match(block.split("\n", 1)[0])
        if heading_match:
            level = len(heading_match.group(1))
            stack = {lvl: txt for lvl, txt in stack.items() if lvl < level}
            stack[level] = heading_match.group(2)
            if current_len >= min_chars:
                flush()
        else:
            key = normalize_for_match(block)
            if len(key) < MIN_KEEP_CHARS or (seen is not None and key in seen):
                continue
            if seen is not None:
                seen.add(key)

        for piece in ([block] if len(block) <= max_chars else _split_long_block(block, max_chars)):
            if current and current_len + 2 + len(piece) > max_chars:
                flush()
            if not current:
                current_heading = " > ".join(stack[lvl] for lvl in sorted(stack))
            current.append(piece)
            current_len += len(piece) + (2 if current_len else 0)

    flush()
    return passages


def build_company_passages(
    company_name: str, company_url: str, pages: Sequence[Dict[str, Any]]
) -> List[Passage]:
    """Segment all pages of one company into passages with stable IDs ("P<page>-S<n>").

    Text that already occurred on an earlier page is not repeated, so a quote is attributed to the first page
    that contains it.
    """
    passages: List[Passage] = []
    seen: Set[str] = set()

    for page_idx, page in enumerate(pages, start=1):
        page_url = page.get("page_url") or ""
        if not page_url or not (page.get("markdown") or "").strip():
            continue
        counter = 0
        for heading, text in segment_markdown(page["markdown"], seen=seen):
            if len(normalize_for_match(text)) < MIN_KEEP_CHARS:
                continue  # only a heading was left
            counter += 1
            passages.append(Passage(
                passage_id=f"P{page_idx:02d}-S{counter:03d}",
                company_name=company_name,
                company_url=company_url,
                page_url=page_url,
                page_title=page.get("title") or "",
                heading=heading,
                text=text,
            ))
    return passages


# ---------------------------------------------------------------------------------------------- prompt text


def render_passages(passages: Sequence[Passage]) -> str:
    """Format passages for a prompt: one header per page, every passage prefixed with its ID."""
    lines: List[str] = []
    current_page: Optional[str] = None
    for passage in passages:
        if passage.page_url != current_page:
            current_page = passage.page_url
            title = f" | {passage.page_title}" if passage.page_title else ""
            lines.append(f"=== PAGE: {passage.page_url}{title} ===")
        lines.append(f"[{passage.passage_id}] {passage.text}")
        lines.append("")
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------------------------- quote check


def split_quote(quote: str) -> List[str]:
    """Normalised fragments of a quote. "..." / "…" / "|" separate fragments that were cut from one passage."""
    fragments = [normalize_for_match(part) for part in re.split(r"\s*(?:\.\.\.|…|\|)\s*", quote or "")]
    return [f for f in fragments if f]


class PassageIndex:
    """Finds the passage that contains a quote."""

    MIN_QUOTE_CHARS = 6

    def __init__(self, passages: Sequence[Passage]):
        self.passages: List[Passage] = list(passages)
        self.by_id: Dict[str, Passage] = {p.passage_id: p for p in self.passages}
        # Padded with spaces so that a quote only matches whole words.
        self._normalised: Dict[str, str] = {p.passage_id: f" {normalize_for_match(p.text)} " for p in self.passages}

    def locate(self, quote: str, passage_id: str = "") -> Tuple[Optional[Passage], str]:
        """Find `quote`. Returns (passage, match_type) with match_type one of:

        "exact"          the quote is in the cited passage,
        "other_passage"  the cited ID was wrong or missing but the quote is in another passage,
        "not_found"      the quote is nowhere in the text (passage is None).
        """
        fragments = split_quote(quote)
        if not fragments or sum(len(f) for f in fragments) < self.MIN_QUOTE_CHARS:
            return None, "not_found"

        def contains(pid: str) -> bool:
            haystack = self._normalised[pid]
            return all(f" {fragment} " in haystack for fragment in fragments)

        cited = (passage_id or "").strip()
        if cited in self.by_id and contains(cited):
            return self.by_id[cited], "exact"
        for passage in self.passages:
            if contains(passage.passage_id):
                return passage, "other_passage"
        return None, "not_found"
