#!/usr/bin/env python3
"""
Standalone text slimmer script for Health Data Companies Analyzer.

Usage:
    python run_slimmer.py outputs/raw_data.csv -o outputs/slimmed_data.csv --ollama-url http://localhost:11434
"""

import sys
import argparse
from health_analyzer.slimmer import run_text_slimming_pipeline, SimpleTextSlimmer
from health_analyzer.utils import setup_logging
from health_analyzer.config import config


def main():
    """Main function for standalone slimmer execution."""
    parser = argparse.ArgumentParser(description="Health Data Companies Text Slimmer")
    parser.add_argument("raw_csv", help="CSV file containing raw crawled data")
    parser.add_argument("--api-key", required=True, help="OpenAI API key")
    parser.add_argument("-o", "--output", help="Output CSV file path")
    parser.add_argument("--openai-url", help="OpenAI base URL")
    parser.add_argument("--openai-model", help="OpenAI model name")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    parser.add_argument("--simple-chunking", action="store_true", 
                       help="Use simple fixed-size chunking (fallback if semantic chunking fails)")
    
    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_level)

    try:
        # Override config if provided
        if args.openai_url:
            config.openai_base_url = args.openai_url
        if args.openai_model:
            config.openai_model = args.openai_model

        # Run slimming pipeline with optional simple chunking
        if args.simple_chunking:
            # Use the simplified version
            from health_analyzer.slimmer import SimpleTextSlimmer
            import pandas as pd
            from health_analyzer.utils import load_from_csv, save_to_csv, ensure_output_dir
            from health_analyzer.models import CompanyData

            slimmer = SimpleTextSlimmer(api_key=args.api_key)
            df = load_from_csv(args.raw_csv)
            companies_data = []
            for _, row in df.iterrows():
                company_data = CompanyData(
                    name=row['company_name'],
                    url=row['url'],
                    domain=row.get('domain', ''),
                    raw_markdown=row.get('raw_markdown', '')
                )
                companies_data.append(company_data)

            slimmed_data = slimmer.process_companies(companies_data)

            # Save results
            if args.output:
                output_path = args.output
            else:
                ensure_output_dir(config.output_dir)
                output_path = f"{config.output_dir}/{config.slimmed_csv_filename}"
            
            save_to_csv(slimmed_data, output_path)
        else:
            # Use the standard pipeline
            output_path = run_text_slimming_pipeline(args.raw_csv, args.output, args.api_key)

        print(f"✅ Text slimming completed successfully! Output: {output_path}")

    except Exception as e:
        print(f"❌ Text slimming failed: {e}")


if __name__ == "__main__":
    main()