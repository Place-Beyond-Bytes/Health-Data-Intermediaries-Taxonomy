#!/usr/bin/env python3
"""
Main entry point for the Health Data Intermediary Analyzer.

Runs the 3-step pipeline:
1. Web crawling with the Firecrawl API (one record per page -> pages.jsonl)
2. Passage selection: pages are cut into passages with IDs, DeepSeek picks the relevant ones (-> passages.jsonl)
3. Taxonomy classification (Value Creation / Delivery / Capture) with DeepSeek; every label is backed by a
   verified quote with its page URL

Usage:
    python main.py --help
    python main.py run-all input/partner_Websites.csv
    python main.py crawl input/partner_Websites.csv
    python main.py select outputs/pages.jsonl
    python main.py analyze-value outputs/passages.jsonl
"""

from health_analyzer.cli import cli

if __name__ == "__main__":
    cli()
