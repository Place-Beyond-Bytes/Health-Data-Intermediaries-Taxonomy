"""Command Line Interface for the Health Analyzer pipeline."""

import click
import logging
import os
from typing import Optional

from .config import config
from .utils import setup_logging
from .crawler import HealthDataCrawler, run_crawling_pipeline
from .selector import run_selection_pipeline
from .slimmer import run_text_slimming_pipeline
from .summarizer import run_text_summarization_pipeline


@click.group()
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.option('--log-file', type=str, help='Log file path')
def cli(verbose: bool, log_file: Optional[str]):
    """Health Data Intermediary Analyzer - crawl, select passages and classify companies on the Value Creation / Delivery / Capture taxonomy, with every answer traced back to a page URL."""
    log_level = "DEBUG" if verbose else "INFO"
    setup_logging(log_level, log_file)


@cli.command()
@click.argument('companies_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=str, help='Output pages.jsonl path')
@click.option('--max-pages', type=int, help='Maximum pages to crawl per company')
@click.option('--resume', is_flag=True, help='Keep the existing output file and only crawl companies that are not in it yet')
def crawl(companies_file: str, output: Optional[str], max_pages: Optional[int], resume: bool):
    """
    Step 1: Crawl company websites using Firecrawl API (one record per page, written to pages.jsonl).
    
    COMPANIES_FILE should be a CSV with 'name' and 'url' columns.
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting web crawling step")
    
    try:
        # Override max pages if specified
        if max_pages:
            config.max_pages_per_company = max_pages
            click.echo(f"Using max pages: {max_pages}")
        
        # Run crawling pipeline
        output_file = run_crawling_pipeline(companies_file, output, resume=resume)
        click.echo(f"Crawling completed! Pages saved to: {output_file}")
        
    except Exception as e:
        logger.error(f"Crawling failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command('select')
@click.argument('pages_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=str, help='Output passages.jsonl path')
def select(pages_file: str, output: Optional[str]):
    """
    Step 2: Cut the crawled pages into passages with IDs and select the relevant ones (Academic Cloud DeepSeek).

    PAGES_FILE should be the pages.jsonl from the crawl step. Replaces the old slim and summarize steps.
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting passage selection step")

    try:
        output_file = run_selection_pipeline(pages_file, output)
        click.echo(f"Passage selection completed! Passages saved to: {output_file}")

    except Exception as e:
        logger.error(f"Passage selection failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command()
@click.argument('raw_csv_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=str, help='Output CSV file path')
def slim(raw_csv_file: str, output: Optional[str]):
    """
    Legacy: slim down raw website text (CSV based; evidence of this route cannot be traced to a page URL).
    
    RAW_CSV_FILE is a CSV with a raw_markdown column. Use "select" instead.
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting text slimming step")
    
    try:
        # Run slimming pipeline
        output_file = run_text_slimming_pipeline(raw_csv_file, output)
        click.echo(f"Text slimming completed! Slimmed data saved to: {output_file}")
        
    except Exception as e:
        logger.error(f"Text slimming failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command()
@click.argument('slimmed_csv_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=str, help='Output CSV file path')
@click.option('--ollama', 'use_ollama', is_flag=True, help='Summarize with a local Ollama model instead of OpenAI')
@click.option('--ollama-embeddings', is_flag=True, help='Use Ollama (instead of OpenAI) embeddings for semantic chunking')
def summarize(slimmed_csv_file: str, output: Optional[str], use_ollama: bool, ollama_embeddings: bool):
    """
    Legacy: semantically chunk and summarize the slimmed text (evidence of this route cannot be traced to a page URL).

    SLIMMED_CSV_FILE should be the output from the legacy slim step. Use "select" instead.
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting text summarization step")

    try:
        output_file = run_text_summarization_pipeline(
            slimmed_csv_file,
            output,
            api_key=config.openai_api_key or None,
            use_ollama=use_ollama,
            use_openai_embeddings=not ollama_embeddings,
        )
        click.echo(f"Text summarization completed! Summarized data saved to: {output_file}")

    except Exception as e:
        logger.error(f"Text summarization failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command('analyze-value')
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--output-dir', '-d', type=str, help='Directory for the output files')
@click.option('--prefix', '-p', type=str, help='File name prefix (default: name of the input file)')
@click.option('--combined-output', '-o', type=str, help='Path of the combined CSV')
def analyze_value(input_file: str, output_dir: Optional[str], prefix: Optional[str], combined_output: Optional[str]):
    """
    Step 3: Run Value Creation, Value Delivery and Value Capture on one passages.jsonl.

    INPUT_FILE should be the passages.jsonl from the select step (a legacy CSV with a summarized_text column also works).
    Writes the three individual tables, one combined table (joined on Company Name) and the evidence tables
    (one row per quote, with its page URL).
    """
    from .taxonomy_combiner import run_combined_analysis_pipeline

    try:
        paths = run_combined_analysis_pipeline(input_file, output_dir, prefix, combined_output)
        for name, path in paths.items():
            click.echo(f"{name}: {path}")
    except Exception as e:
        logging.getLogger(__name__).error(f"Value analysis failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command('combine-value')
@click.argument('result_csv_files', nargs=-1, required=True, type=click.Path(exists=True))
@click.option('--output', '-o', type=str, required=True, help='Path of the combined CSV')
def combine_value(result_csv_files, output: str):
    """
    Combine existing Value Creation / Delivery / Capture result tables by Company Name.

    RESULT_CSV_FILES are the tables to merge, in the column order wanted.
    """
    from .taxonomy_combiner import combine_result_tables

    try:
        click.echo(f"Combined table saved to: {combine_result_tables(list(result_csv_files), output)}")
    except Exception as e:
        logging.getLogger(__name__).error(f"Combining failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command()
@click.argument('companies_file', type=click.Path(exists=True))
@click.option('--output-dir', '-d', type=str, help='Output directory for all files')
@click.option('--max-pages', type=int, help='Maximum pages to crawl per company')
def run_all(companies_file: str, output_dir: Optional[str], max_pages: Optional[int]):
    """
    Run the complete pipeline: crawl -> select passages -> taxonomy analysis.

    COMPANIES_FILE should be a CSV with 'name', 'url' and 'country' columns.
    """
    from .taxonomy_combiner import run_combined_analysis_pipeline

    logger = logging.getLogger(__name__)
    logger.info("Starting complete pipeline")

    try:
        if output_dir:
            config.output_dir = output_dir
        if max_pages:
            config.max_pages_per_company = max_pages

        click.echo("Step 1/3: Crawling websites...")
        pages_file = run_crawling_pipeline(companies_file)
        click.echo(f"✓ Step 1 completed: {pages_file}")

        click.echo("Step 2/3: Selecting passages...")
        passages_file = run_selection_pipeline(pages_file)
        click.echo(f"✓ Step 2 completed: {passages_file}")

        click.echo("Step 3/3: Classifying on the taxonomy...")
        paths = run_combined_analysis_pipeline(passages_file)
        click.echo(f"✓ Step 3 completed: {paths['combined']}")

        click.echo("\n🎉 Complete pipeline finished successfully!")
        for name, path in paths.items():
            click.echo(f"  {name}: {path}")

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command()
def status():
    """Check the status of required services (API keys, Ollama)."""
    click.echo("Checking system status...\n")

    click.echo("API Keys:")
    for label, value in (
        ("Firecrawl (crawl)", config.firecrawl_api_key),
        ("Academic Cloud (passage selection + taxonomy analysis)", config.academic_cloud_api_key),
        ("OpenAI (only for the legacy slim / summarize steps)", config.openai_api_key),
    ):
        click.echo(f"  {'✓' if value else '✗'} {label}: {'set' if value else 'missing'}")

    click.echo("\nOllama Service (optional, only for local summarization):")
    try:
        import requests

        response = requests.get(f"{config.ollama_base_url}/api/tags", timeout=5)
        if response.status_code == 200:
            click.echo(f"  ✓ Ollama connected at {config.ollama_base_url}")
        else:
            click.echo(f"  ✗ Ollama returned status {response.status_code}")
    except Exception as e:
        click.echo(f"  ✗ Ollama not reachable: {e}")

    click.echo("\nOutput Configuration:")
    click.echo(f"  Output directory: {config.output_dir}")
    if os.path.exists(config.output_dir):
        click.echo("  ✓ Output directory exists")
    else:
        click.echo("  ⚠ Output directory will be created")


@cli.command()
def config_info():
    """Display current configuration settings."""
    click.echo("Current Configuration:")
    click.echo(f"  Max pages per company: {config.max_pages_per_company}")
    click.echo(f"  Batch size: {config.batch_size}")
    click.echo(f"  Output directory: {config.output_dir}")
    click.echo(f"  Ollama URL: {config.ollama_base_url}")
    click.echo(f"  Ollama model: {config.ollama_model}")
    click.echo(f"  Pages file: {config.pages_jsonl_filename}")
    click.echo(f"  Passages file: {config.passages_jsonl_filename}")
    click.echo(f"  Max selected characters per company: {config.max_selected_chars}")
    click.echo(f"  Legacy raw CSV filename: {config.raw_csv_filename}")
    click.echo(f"  Legacy slimmed CSV filename: {config.slimmed_csv_filename}")
    click.echo(f"  Legacy summarized CSV filename: {config.summarized_csv_filename}")


if __name__ == "__main__":
    cli()