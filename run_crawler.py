#!/usr/bin/env python3
"""
Standalone crawler script for Health Data Companies Analyzer.

Usage:
    python run_crawler.py examples/companies.csv -o outputs/output.csv --api-key YOUR_KEY --max-pages 30
"""

import sys
import argparse
from health_analyzer.crawler import run_crawling_pipeline
from health_analyzer.utils import setup_logging
from health_analyzer.config import config


def main():
    """Main function for standalone crawler execution."""
    parser = argparse.ArgumentParser(description="Health Data Companies Crawler")
    parser.add_argument("companies_csv", help="CSV file containing company names and URLs")
    parser.add_argument("-o", "--output", help="Output CSV file path")
    parser.add_argument("--api-key", help="Firecrawl API key")
    parser.add_argument("--max-pages", type=int, help="Maximum pages to crawl per company")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    try:
        # Set configuration if provided
        if args.api_key:
            config.firecrawl_api_key = args.api_key
        if args.max_pages:
            config.max_pages_per_company = args.max_pages
        
        # Run crawling pipeline
        output_path = run_crawling_pipeline(args.companies_csv, args.output)
        print(f"✅ Crawling completed successfully! Output: {output_path}")
        
    except Exception as e:
        print(f"❌ Crawling failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()