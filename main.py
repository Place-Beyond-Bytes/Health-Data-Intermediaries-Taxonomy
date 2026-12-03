#!/usr/bin/env python3
"""
Main entry point for the Health Data Intermediary Analyzer.

Runs the 4-step pipeline:
1. Web crawling with the Firecrawl API
2. Text slimming (removal of irrelevant passages) with an LLM
3. Semantic chunking and summarization with an LLM
4. Taxonomy classification (Value Creation / Delivery / Capture) with DeepSeek

Usage:
    python main.py --help
    python main.py run-all input/partner_Websites.csv
    python main.py crawl input/partner_Websites.csv
    python main.py slim outputs/raw_crawled_data.csv
    python main.py summarize outputs/slimmed_text_data.csv
    python main.py analyze-value outputs/summarized_text_data.csv
"""

from health_analyzer.cli import cli

if __name__ == "__main__":
    cli()
