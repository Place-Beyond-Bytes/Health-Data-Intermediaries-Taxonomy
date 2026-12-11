"""Offline tests for the evidence-traceability flow (no network: the LLM is replaced by a scripted fake).

Run from the repository root:  python -m unittest discover -s tests -v
"""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import pandas as pd

from health_analyzer.analyzer_value_capture import ValueCaptureAnalyzer
from health_analyzer.passages import (
    Passage, PassageIndex, build_company_passages, load_company_passages, read_jsonl, render_passages,
    segment_markdown, write_jsonl,
)
from health_analyzer.selector import PassageSelector
from health_analyzer.taxonomy_base import INSUFFICIENT, evidence_table_path
from health_analyzer.taxonomy_combiner import TaxonomyCombiner


class FakeClient:
    """Mimics client.chat.completions.create; hands out scripted answers and records the prompts."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.prompts.append(kwargs["messages"][-1]["content"])
        content = self.answers.pop(0)
        if callable(content):
            content = content(self.prompts[-1])
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


FILLER = (" The consortium was founded by clinicians and engineers who wanted trustworthy, auditable exchange of"
          " patient-level data between hospitals, registries and research groups across several European countries.") * 2

ABOUT_MD = f"""# About Acme

Acme operates a secure data platform that connects hospitals with research institutes.

{FILLER.strip()}

## Pricing

Universities pay an annual subscription. Commercial customers are charged per dataset licence.

[![logo](https://acme.example/logo.png)](https://acme.example)

[Home](https://acme.example/) [Contact](https://acme.example/contact)
"""
PAGES = [
    {"page_url": "https://acme.example/about", "title": "About", "markdown": ABOUT_MD},
    {"page_url": "https://acme.example/team", "title": "Team",
     "markdown": "# Team\n\nAcme operates a secure data platform that connects hospitals with research institutes.\n\n"
                 "Our governance board is funded by a public research grant from the ministry."},
]


def make_passages():
    return build_company_passages("Acme", "https://acme.example", PAGES)


class SegmentationTests(unittest.TestCase):
    def test_structure_ids_and_cleaning(self):
        passages = make_passages()
        self.assertTrue(passages)
        self.assertEqual(len({p.passage_id for p in passages}), len(passages))
        self.assertEqual(passages[0].passage_id, "P01-S001")
        text = " ".join(p.text for p in passages)
        self.assertNotIn("logo.png", text)          # images removed
        self.assertNotIn("](", text)                # links reduced to their text
        self.assertIn("annual subscription", text)

    def test_text_repeated_on_a_later_page_is_not_duplicated(self):
        passages = make_passages()
        platform = [p for p in passages if "secure data platform" in p.text]
        self.assertEqual(len(platform), 1)
        self.assertEqual(platform[0].page_url, "https://acme.example/about")  # first page wins
        self.assertEqual([p.passage_id for p in passages], ["P01-S001", "P01-S002", "P02-S001"])
        self.assertTrue(all("Home" not in p.text for p in passages))  # menu line dropped

    def test_long_block_is_split(self):
        md = "# T\n\n" + " ".join(f"Sentence number {i} about health data sharing." for i in range(300))
        parts = segment_markdown(md)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(text) <= 2000 for _, text in parts))


class QuoteLocationTests(unittest.TestCase):
    def setUp(self):
        self.passages = make_passages()
        self.index = PassageIndex(self.passages)
        self.pricing = next(p for p in self.passages if "annual subscription" in p.text)

    def test_exact_and_format_insensitive(self):
        p, kind = self.index.locate("universities pay an ANNUAL subscription", self.pricing.passage_id)
        self.assertEqual((p.passage_id, kind), (self.pricing.passage_id, "exact"))

    def test_wrong_id_is_corrected(self):
        p, kind = self.index.locate("Universities pay an annual subscription", "P01-S001")
        self.assertEqual(kind, "other_passage")
        self.assertEqual(p.passage_id, self.pricing.passage_id)

    def test_ellipsis_fragments(self):
        p, kind = self.index.locate("Universities pay ... charged per dataset licence", self.pricing.passage_id)
        self.assertEqual(kind, "exact")

    def test_invented_quote_not_found(self):
        self.assertEqual(self.index.locate("Everything is free for everyone", self.pricing.passage_id), (None, "not_found"))

    def test_partial_word_does_not_match(self):
        self.assertEqual(self.index.locate("annual subscrip", self.pricing.passage_id)[1], "not_found")


class SelectorTests(unittest.TestCase):
    def test_selection_budget_and_fail_open(self):
        passages = make_passages()
        ids = [p.passage_id for p in passages]
        client = FakeClient(json.dumps({"keep": [{"id": ids[0], "score": 3}, {"id": "BOGUS", "score": 3}]}))
        with mock.patch("health_analyzer.selector.time.sleep"):
            selected = PassageSelector(client=client).select_company(passages)
        self.assertEqual([p.passage_id for p in selected], [ids[0]])
        self.assertEqual(passages[0].score, 3)

        passages = make_passages()
        client = FakeClient("this is not json", "still not json", "nope")  # 3 attempts -> unusable
        with mock.patch("health_analyzer.selector.time.sleep"), mock.patch("health_analyzer.llm.time.sleep"):
            selected = PassageSelector(client=client).select_company(passages)
        self.assertEqual(len(selected), len(passages))  # fail open: nothing silently disappears

    def test_budget_trims_least_relevant_first(self):
        passages = make_passages()
        for p, letter in zip(passages, "abc"):
            p.text = letter * 100
        keep = {"keep": [{"id": p.passage_id, "score": s} for p, s in zip(passages, (1, 3, 2))]}
        client = FakeClient(json.dumps(keep))
        with mock.patch("health_analyzer.selector.time.sleep"), mock.patch("health_analyzer.selector.config.max_selected_chars", 250):
            selected = PassageSelector(client=client).select_company(passages)
        self.assertEqual([p.passage_id for p in selected], ["P01-S002", "P02-S001"])  # score-1 passage trimmed first


def capture_answer(passages, quote_by_key):
    """Scripted model answer for the 5 value-capture fields. quote_by_key: key -> (label, passage_id, quote)."""
    answer = {}
    for spec in ValueCaptureAnalyzer.fields:
        if spec.key in quote_by_key:
            label, pid, quote = quote_by_key[spec.key]
            answer[spec.key] = label
            answer[spec.evidence_key] = [{"label": label, "passage_id": pid, "quote": quote}]
        else:
            answer[spec.key] = INSUFFICIENT
            answer[spec.evidence_key] = []
    return json.dumps(answer)


class AnalyzerTests(unittest.TestCase):
    def setUp(self):
        self.passages = make_passages()
        self.pricing = next(p for p in self.passages if "annual subscription" in p.text)
        self.funding = next(p for p in self.passages if "research grant" in p.text)

    def analyze(self, *answers):
        client = FakeClient(*answers)
        with mock.patch("health_analyzer.llm.time.sleep"):
            result = ValueCaptureAnalyzer(client=client).analyze_company("Acme", "https://acme.example", self.passages)
        return result, client

    def test_prompt_shows_ids_and_pages(self):
        _, client = self.analyze(capture_answer(self.passages, {}))
        prompt = client.prompts[0]
        self.assertIn(f"[{self.pricing.passage_id}]", prompt)
        self.assertIn("=== PAGE: https://acme.example/about | About ===", prompt)

    def test_verified_quote_carries_page_url(self):
        answer = capture_answer(self.passages, {
            "revenue_model": ("Subscription / membership", self.pricing.passage_id, "Universities pay an annual subscription"),
        })
        result, _ = self.analyze(answer)
        self.assertEqual(result.values["revenue_model"], "Subscription / membership")
        self.assertEqual(result.values["revenue_model_evidence"],
                         '"Universities pay an annual subscription" (https://acme.example/about)')
        self.assertEqual(result.evidence[0].page_url, "https://acme.example/about")
        self.assertEqual(result.evidence[0].match_type, "exact")

    def test_wrong_passage_id_is_corrected_to_real_page(self):
        answer = capture_answer(self.passages, {
            "revenue_model": ("Public funding / grant-based", self.pricing.passage_id, "funded by a public research grant"),
        })
        result, _ = self.analyze(answer)
        self.assertEqual(result.values["revenue_model"], "Public funding / grant-based")
        self.assertEqual(result.evidence[0].page_url, "https://acme.example/team")
        self.assertEqual(result.evidence[0].match_type, "other_passage")

    def test_invented_quote_drops_label_after_failed_repair(self):
        answer = capture_answer(self.passages, {
            "revenue_model": ("Subscription / membership", self.pricing.passage_id, "Members pay monthly dues of 50 euro"),
        })
        repair = json.dumps({"results": [{"task_id": 1, "quote": None}]})
        result, client = self.analyze(answer, repair)
        self.assertEqual(result.values["revenue_model"], INSUFFICIENT)
        self.assertEqual(result.values["revenue_model_evidence"], "None")
        self.assertEqual(result.evidence, [])
        self.assertEqual(len(client.prompts), 2)  # classification + one repair call

    def test_repair_recovers_a_sloppy_quote(self):
        answer = capture_answer(self.passages, {
            "revenue_model": ("Subscription / membership", self.pricing.passage_id, "Universities pay a yearly fee"),
        })
        repair = json.dumps({"results": [{"task_id": 1, "quote": "Universities pay an annual subscription."}]})
        result, _ = self.analyze(answer, repair)
        self.assertEqual(result.values["revenue_model"], "Subscription / membership")
        self.assertEqual(result.evidence[0].page_url, "https://acme.example/about")

    def test_label_without_any_evidence_is_dropped(self):
        answer = json.loads(capture_answer(self.passages, {}))
        answer["revenue_model"] = "Subscription / membership"
        result, client = self.analyze(json.dumps(answer))
        self.assertEqual(result.values["revenue_model"], INSUFFICIENT)
        self.assertEqual(len(client.prompts), 1)  # nothing to repair without a cited passage

    def test_multi_label_cell_is_prefixed_with_label(self):
        answer = json.loads(capture_answer(self.passages, {}))
        answer["revenue_model"] = "Subscription / membership; Licensing (per-dataset)"
        answer["revenue_model_evidence"] = [
            {"label": "Subscription / membership", "passage_id": self.pricing.passage_id, "quote": "annual subscription"},
            {"label": "Licensing (per-dataset)", "passage_id": self.pricing.passage_id, "quote": "charged per dataset licence"},
        ]
        result, _ = self.analyze(json.dumps(answer))
        cell = result.values["revenue_model_evidence"]
        self.assertTrue(cell.startswith('Subscription / membership: "annual subscription" (https://acme.example/about)'))
        self.assertIn('Licensing (per-dataset): "charged per dataset licence"', cell)

    def test_legacy_plain_text_still_works(self):
        client = FakeClient(capture_answer([], {"revenue_model": ("Subscription / membership", "P00-S000", "annual subscription")}))
        with mock.patch("health_analyzer.llm.time.sleep"):
            result = ValueCaptureAnalyzer(client=client).analyze_company(
                "Acme", "https://acme.example", "Universities pay an annual subscription.")
        self.assertEqual(result.values["revenue_model"], "Subscription / membership")
        self.assertEqual(result.evidence[0].page_url, "https://acme.example")

    def test_empty_content_is_an_error_row(self):
        empty = ValueCaptureAnalyzer(client=FakeClient()).analyze_company("Acme", "u", [])
        self.assertTrue(empty.values["revenue_model"].startswith("ERROR"))


class CrawlerTests(unittest.TestCase):
    """The crawler keeps one record per page (Firecrawl is faked)."""

    def make_crawler(self):
        from health_analyzer.crawler import HealthDataCrawler

        docs = [
            {"markdown": ABOUT_MD, "metadata": {"url": "https://acme.example/about", "title": "About"}},
            {"markdown": "  ", "metadata": {"url": "https://acme.example/empty"}},
            {"markdown": "x", "metadata": {"url": "https://acme.example/blog/1"}},
            {"markdown": "x", "metadata": {"url": "https://acme.example/blog/2"}},
            {"markdown": "x", "metadata": {"url": "https://acme.example/blog/3"}},
            {"markdown": "x", "metadata": {"url": "https://acme.example/blog/4"}},
        ]
        with mock.patch("health_analyzer.crawler.FirecrawlApp"):
            crawler = HealthDataCrawler(api_key="x")
        crawler.app = SimpleNamespace(crawl_url=lambda url, params=None: {"data": docs})
        return crawler

    def test_pages_are_written_per_page_and_resume_skips_done_companies(self):
        crawler = self.make_crawler()
        companies = [{"name": "Acme", "url": "acme.example", "country": float("nan")},
                     {"name": "Other", "url": "other.example", "country": "DE"}]
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "pages.jsonl")
            with mock.patch("health_analyzer.crawler.time.sleep"):
                crawler.crawl_companies(companies[:1], output_file=out)
                crawler.crawl_companies(companies, output_file=out, skip_companies={r["company_name"] for r in read_jsonl(out)})
            records = read_jsonl(out)
            self.assertEqual([r["company_name"] for r in records].count("Acme"), 4)  # about + 3 of the 4 blog pages
            self.assertEqual([r["company_name"] for r in records].count("Other"), 4)
            self.assertEqual(records[0]["page_url"], "https://acme.example/about")
            self.assertEqual(records[0]["title"], "About")
            self.assertEqual(records[0]["markdown"], ABOUT_MD)  # stored as crawled
            self.assertEqual(records[0]["country"], "")

    def test_failed_crawl_leaves_a_placeholder_record(self):
        crawler = self.make_crawler()

        def boom(url, params=None):
            raise RuntimeError("firecrawl down")

        crawler.app = SimpleNamespace(crawl_url=boom)
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "pages.jsonl")
            with mock.patch("health_analyzer.crawler.time.sleep"):
                crawler.crawl_companies([{"name": "Acme", "url": "https://acme.example", "country": "DE"}], output_file=out)
            (record,) = read_jsonl(out)
            self.assertEqual(record["page_url"], "")
            self.assertIn("firecrawl down", record["error"])


class PipelineTests(unittest.TestCase):
    def test_jsonl_roundtrip_tables_and_combined_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            passages = make_passages()
            for p in passages:
                p.selected = True
            records = [p.to_record() for p in passages] + [
                {"company_name": "Empty Co", "company_url": "https://empty.example", "passage_id": "", "page_url": "", "text": ""}
            ]
            source = os.path.join(tmp, "passages.jsonl")
            write_jsonl(source, records)

            companies = load_company_passages(source)
            self.assertEqual([c["company_name"] for c in companies], ["Acme", "Empty Co"])
            self.assertEqual(len(companies[0]["passages"]), len(passages))
            self.assertEqual(companies[1]["passages"], [])
            self.assertIn("[P01-S001]", render_passages(companies[0]["passages"]))

            pricing = next(p for p in passages if "annual subscription" in p.text)
            answer = capture_answer(passages, {
                "revenue_model": ("Subscription / membership", pricing.passage_id, "Universities pay an annual subscription"),
            })
            # all three analyzers share one fake client: 3 companies-with-content calls (Empty Co makes none)
            client = FakeClient(answer, answer, answer)
            with mock.patch("health_analyzer.taxonomy_base.make_client", return_value=client), \
                 mock.patch("health_analyzer.taxonomy_base.time.sleep"), mock.patch("health_analyzer.llm.time.sleep"), \
                 mock.patch("health_analyzer.taxonomy_combiner.TaxonomyCombiner._analyzer_class",
                            side_effect=lambda *_: ValueCaptureAnalyzer):
                paths = TaxonomyCombiner().run_all(source, output_dir=tmp, prefix="t")

            wide = pd.read_csv(paths["value_creation"], dtype=str, keep_default_na=False, encoding="utf-8-sig")
            self.assertEqual(list(wide["Company Name"]), ["Acme", "Empty Co"])
            self.assertTrue(wide.loc[1, "Revenue Model"].startswith("ERROR"))
            self.assertIn("(https://acme.example/about)", wide.loc[0, "Revenue Model (Evidence)"])

            evidence = pd.read_csv(evidence_table_path(paths["value_creation"]), dtype=str, keep_default_na=False, encoding="utf-8-sig")
            self.assertEqual(list(evidence["Page URL"]), ["https://acme.example/about"])
            combined_evidence = pd.read_csv(paths["evidence"], dtype=str, keep_default_na=False, encoding="utf-8-sig")
            self.assertEqual(len(combined_evidence), 3)  # one quote from each of the three analyzer runs
            self.assertEqual(list(combined_evidence.columns)[:2], ["Company Name", "Company URL"])


if __name__ == "__main__":
    unittest.main()
