"""Configuration management for the health analyzer."""

import os
from typing import Optional
try:
    from pydantic_settings import BaseSettings
except ImportError:
    from pydantic import BaseSettings
from pydantic import Field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config(BaseSettings):
    """Configuration settings for the health analyzer pipeline."""
    
    # API Keys
    firecrawl_api_key: str = Field(default="", env="FIRECRAWL_API_KEY")
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    academic_cloud_api_key: str = Field(default="", env="ACADEMIC_CLOUD_API_KEY")
    
    # Ollama Configuration
    ollama_base_url: str = Field(default="http://localhost:11434", env="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="gemma2:27b", env="OLLAMA_MODEL")
    use_ollama: bool = Field(default=False, env="USE_OLLAMA")
    
    # OpenAI Configuration
    openai_base_url: str = Field(default="https://api.openai.com/v1", env="OPENAI_BASE_URL")
    openai_model: str = Field(default="gpt-3.5-turbo", env="OPENAI_MODEL")

    # Academic Cloud API Configuration
    academic_cloud_base_url: str = Field(default="https://chat-ai.academiccloud.de/v1", env="ACADEMIC_CLOUD_BASE_URL")
    academic_cloud_model: str = Field(default="deepseek-v4-flash-0731", env="ACADEMIC_CLOUD_MODEL")
    
    # Processing Configuration
    max_pages_per_company: int = Field(default=35, env="MAX_PAGES_PER_COMPANY")
    batch_size: int = Field(default=5, env="BATCH_SIZE")
    
    # Passage selection (stage 2): how much text per company is passed on to the classifier
    max_selected_chars: int = Field(default=40000, env="MAX_SELECTED_CHARS")
    selection_batch_chars: int = Field(default=20000, env="SELECTION_BATCH_CHARS")
    selection_max_tokens: int = Field(default=20000, env="SELECTION_MAX_TOKENS")

    # Output Configuration
    output_dir: str = Field(default="output", env="OUTPUT_DIR")
    pages_jsonl_filename: str = Field(default="pages.jsonl")
    passages_jsonl_filename: str = Field(default="passages.jsonl")
    # Legacy (CSV based slim / summarize stages)
    raw_csv_filename: str = Field(default="raw_crawled_data.csv")
    slimmed_csv_filename: str = Field(default="slimmed_text_data.csv")
    summarized_csv_filename: str = Field(default="summarized_text_data.csv")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global config instance
config = Config()