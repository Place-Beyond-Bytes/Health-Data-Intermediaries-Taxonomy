#!/usr/bin/env python3
"""
Standalone table analyzer script for Health Data Companies Analyzer.

Usage:
    python run_analyzer.py outputs/slimmed_data.csv -o outputs/final_table.csv --api-key YOUR_OPENAI_KEY
"""

import sys
import argparse
from health_analyzer.analyzer import run_table_analysis_pipeline
from health_analyzer.utils import setup_logging
from health_analyzer.config import config


def main():
    """Main function for standalone analyzer execution."""
    parser = argparse.ArgumentParser(description="Health Data Companies Table Analyzer")
    parser.add_argument("slimmed_csv", help="CSV file containing slimmed text data")
    parser.add_argument("-o", "--output", help="Output CSV file path")
    parser.add_argument("--api-key", help="OpenAI API key")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    try:
        # Set API key if provided
        if args.api_key:
            config.academic_cloud_api_key = args.api_key
        
        # Run analysis pipeline
        output_path = run_table_analysis_pipeline(args.slimmed_csv, args.output)
        print(f"✅ Table analysis completed successfully! Output: {output_path}")
        
    except Exception as e:
        print(f"❌ Table analysis failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()