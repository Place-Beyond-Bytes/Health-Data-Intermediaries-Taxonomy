#!/usr/bin/env python3
"""
Main entry point for the Health Data Companies Analyzer.

This script provides a command-line interface for running the 3-step pipeline:
1. Web crawling with Firecrawl API
2. Text slimming with Ollama (Gemma model)
3. Table generation with GPT-4

Usage:
    python main.py --help
    python main.py run-all companies.csv
    python main.py crawl companies.csv
    python main.py slim raw_data.csv
    python main.py analyze slimmed_data.csv
"""

from health_analyzer.cli import cli

if __name__ == "__main__":
    cli()