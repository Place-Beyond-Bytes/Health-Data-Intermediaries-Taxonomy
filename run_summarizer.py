"""
Standalone text summarizer script for Health Data Companies Analyzer.

Usage:
    OpenAI Embeddings + Local Summarizer:python run_summarizer.py outputs/batch2_slimmed.csv -o outputs/batch2_summarized_data.csv --ollama --ollama-model "granite3.3:8b" --api-key "your-openai-key" --use-openai-embeddings
    All Local: python run_summarizer.py outputs/batch2_slimmed.csv -o outputs/batch2_summarized_data.csv --ollama --ollama-model "granite3.3:8b" --use-ollama-embeddings
    All OpenAI: python run_summarizer.py outputs/batch2_slimmed.csv -o outputs/batch2_summarized_data.csv --openai --api-key "your-openai-key" --use-openai-embeddings
"""

import sys
import argparse
from health_analyzer.summarizer import run_text_summarization_pipeline
from health_analyzer.utils import setup_logging
from health_analyzer.config import config


def main():
    """Main function for standalone summarizer execution."""
    parser = argparse.ArgumentParser(description="Health Data Companies Text Summarizer (Supports OpenAI and Ollama)")
    
    # Input/output arguments
    parser.add_argument("slimmed_csv", help="CSV file containing slimmed text data")
    parser.add_argument("-o", "--output", help="Output CSV file path")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    
    # Model selection
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--openai", action="store_true", help="Use OpenAI models")
    model_group.add_argument("--ollama", action="store_true", help="Use Ollama local models")
    
    # OpenAI arguments
    openai_group = parser.add_argument_group("OpenAI Options")
    openai_group.add_argument("--api-key", help="OpenAI API key (required if using OpenAI or OpenAI embeddings)")
    openai_group.add_argument("--openai-url", help="Custom OpenAI base URL (optional)")
    openai_group.add_argument("--openai-model", help="OpenAI model name (optional)")
    
    # Ollama arguments
    ollama_group = parser.add_argument_group("Ollama Options")
    ollama_group.add_argument("--ollama-model", help="Ollama model name (default: llama2)")
    ollama_group.add_argument("--ollama-url", help="Ollama base URL (default: http://localhost:11434)")
    
    # Embedding options
    embedding_group = parser.add_argument_group("Embedding Options")
    embedding_group.add_argument("--use-openai-embeddings", action="store_true", 
                               help="Use OpenAI embeddings for faster semantic chunking (recommended)")
    embedding_group.add_argument("--use-ollama-embeddings", action="store_true", 
                               help="Use Ollama embeddings for semantic chunking (slower)")
    
    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_level)

    # Validate arguments
    if (args.openai or args.use_openai_embeddings) and not args.api_key and not config.openai_api_key:
        parser.error("--api-key is required when using OpenAI or OpenAI embeddings")
    
    if args.ollama:
        if not args.ollama_model and not config.ollama_model:
            parser.error("--ollama-model is required when using Ollama")

    # Determine embedding strategy
    if args.use_openai_embeddings and args.use_ollama_embeddings:
        parser.error("Cannot use both --use-openai-embeddings and --use-ollama-embeddings")
    
    use_openai_embeddings = True  # Default to faster OpenAI embeddings
    if args.use_ollama_embeddings:
        use_openai_embeddings = False
    elif args.use_openai_embeddings:
        use_openai_embeddings = True

    try:
        # Override config if provided
        if args.openai_url:
            config.openai_base_url = args.openai_url
        if args.openai_model:
            config.openai_model = args.openai_model
        if args.ollama_model:
            config.ollama_model = args.ollama_model
        if args.ollama_url:
            config.ollama_base_url = args.ollama_url

        # Run summarization pipeline
        output_path = run_text_summarization_pipeline(
            slimmed_csv_file=args.slimmed_csv,
            output_file=args.output,
            api_key=args.api_key,
            use_ollama=args.ollama,
            ollama_model=args.ollama_model,
            ollama_base_url=args.ollama_url,
            openai_model=args.openai_model,
            openai_base_url=args.openai_url,
            use_openai_embeddings=use_openai_embeddings
        )

        provider = "Ollama" if args.ollama else "OpenAI"
        embedding_provider = "OpenAI" if use_openai_embeddings else "Ollama"
        print(f"✅ Text summarization completed successfully!")
        print(f"   LLM Provider: {provider}")
        print(f"   Embedding Provider: {embedding_provider}")
        print(f"   Output: {output_path}")

    except Exception as e:
        print(f"❌ Text summarization failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()