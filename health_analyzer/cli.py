"""Command Line Interface for the Health Analyzer pipeline."""

import click
import logging
import os
from typing import Optional

from .config import config
from .utils import setup_logging
from .crawler import HealthDataCrawler, run_crawling_pipeline
from .slimmer import TextSlimmer, run_text_slimming_pipeline
from .analyzer import TableAnalyzer, run_table_analysis_pipeline


@click.group()
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.option('--log-file', type=str, help='Log file path')
def cli(verbose: bool, log_file: Optional[str]):
    """Health Data Companies Analyzer - A 3-step LLM pipeline for analyzing European health data companies."""
    log_level = "DEBUG" if verbose else "INFO"
    setup_logging(log_level, log_file)


@cli.command()
@click.argument('companies_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=str, help='Output CSV file path')
@click.option('--max-pages', type=int, help='Maximum pages to crawl per company')
def crawl(companies_file: str, output: Optional[str], max_pages: Optional[int]):
    """
    Step 1: Crawl company websites using Firecrawl API.
    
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
        output_file = run_crawling_pipeline(companies_file, output)
        click.echo(f"Crawling completed! Raw data saved to: {output_file}")
        
    except Exception as e:
        logger.error(f"Crawling failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command()
@click.argument('raw_csv_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=str, help='Output CSV file path')
def slim(raw_csv_file: str, output: Optional[str]):
    """
    Step 2: Slim down text using Ollama (Gemma model).
    
    RAW_CSV_FILE should be the output from the crawl step.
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
def analyze(slimmed_csv_file: str, output: Optional[str]):
    """
    Step 3: Generate structured table using GPT-4.
    
    SLIMMED_CSV_FILE should be the output from the slim step.
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting table analysis step")
    
    try:
        # Run analysis pipeline
        output_file = run_table_analysis_pipeline(slimmed_csv_file, output)
        click.echo(f"Table analysis completed! Final table saved to: {output_file}")
        
    except Exception as e:
        logger.error(f"Table analysis failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command('analyze-value')
@click.argument('slimmed_csv_file', type=click.Path(exists=True))
@click.option('--output-dir', '-d', type=str, help='Directory for the four output files')
@click.option('--prefix', '-p', type=str, help='File name prefix (default: name of the input file)')
@click.option('--combined-output', '-o', type=str, help='Path of the combined CSV')
def analyze_value(slimmed_csv_file: str, output_dir: Optional[str], prefix: Optional[str], combined_output: Optional[str]):
    """
    Run Value Creation, Value Delivery and Value Capture on one slimmed CSV.

    Writes the three individual tables plus one combined table (joined on Company Name).
    """
    from .taxonomy_combiner import run_combined_analysis_pipeline

    try:
        paths = run_combined_analysis_pipeline(slimmed_csv_file, output_dir, prefix, combined_output)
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
    Run the complete 3-step pipeline: crawl -> slim -> analyze.
    
    COMPANIES_FILE should be a CSV with 'name' and 'url' columns.
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting complete pipeline")
    
    try:
        # Set output directory
        if output_dir:
            config.output_dir = output_dir
        
        # Override max pages if specified
        if max_pages:
            config.max_pages_per_company = max_pages
        
        # Step 1: Crawl
        click.echo("Step 1/3: Crawling websites...")
        raw_csv_file = run_crawling_pipeline(companies_file)
        click.echo(f"✓ Step 1 completed: {raw_csv_file}")
        
        # Step 2: Slim
        click.echo("Step 2/3: Slimming text with Ollama...")
        slimmed_csv_file = run_text_slimming_pipeline(raw_csv_file)
        click.echo(f"✓ Step 2 completed: {slimmed_csv_file}")
        
        # Step 3: Analyze
        click.echo("Step 3/3: Analyzing with GPT-4...")
        final_csv_file = run_table_analysis_pipeline(slimmed_csv_file)
        click.echo(f"✓ Step 3 completed: {final_csv_file}")
        
        click.echo("\n🎉 Complete pipeline finished successfully!")
        click.echo(f"Final results: {final_csv_file}")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command()
def status():
    """Check the status of required services (Ollama, API keys)."""
    click.echo("Checking system status...\n")
    
    # Check API keys
    click.echo("API Keys:")
    try:
        firecrawl_key = config.firecrawl_api_key
        click.echo(f"  ✓ Firecrawl API key: {'*' * min(len(firecrawl_key), 8)}...")
    except:
        click.echo("  ✗ Firecrawl API key: Missing")
    
    try:
        openai_key = config.openai_api_key
        click.echo(f"  ✓ OpenAI API key: {'*' * min(len(openai_key), 8)}...")
    except:
        click.echo("  ✗ OpenAI API key: Missing")
    
    # Check Ollama
    click.echo("\nOllama Service:")
    try:
        slimmer = TextSlimmer()
        if slimmer._test_connection():
            click.echo(f"  ✓ Ollama connected at {config.ollama_base_url}")
            click.echo(f"  ✓ Model {config.ollama_model} available")
        else:
            click.echo(f"  ✗ Ollama connection failed")
    except Exception as e:
        click.echo(f"  ✗ Ollama error: {e}")
    
    # Check output directory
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
    click.echo(f"  Raw CSV filename: {config.raw_csv_filename}")
    click.echo(f"  Slimmed CSV filename: {config.slimmed_csv_filename}")
    click.echo(f"  Final CSV filename: {config.final_csv_filename}")


if __name__ == "__main__":
    cli()