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
    
    # OpenAI Configuration (ADD THESE)
    openai_base_url: str = Field(default="https://api.openai.com/v1", env="OPENAI_BASE_URL")
    openai_model: str = Field(default="gpt-3.5-turbo", env="OPENAI_MODEL")

    # Academic Cloud API Configuration
    academic_cloud_base_url: str = Field(default="https://chat-ai.academiccloud.de/v1", env="ACADEMIC_CLOUD_BASE_URL")
    academic_cloud_model: str = Field(default="deepseek-v4-flash", env="ACADEMIC_CLOUD_MODEL")
    
    # Processing Configuration
    max_pages_per_company: int = Field(default=35, env="MAX_PAGES_PER_COMPANY")
    batch_size: int = Field(default=5, env="BATCH_SIZE")
    
    # Output Configuration
    output_dir: str = Field(default="output", env="OUTPUT_DIR")
    raw_csv_filename: str = Field(default="raw_crawled_data.csv")
    slimmed_csv_filename: str = Field(default="slimmed_text_data.csv")
    final_csv_filename: str = Field(default="final_analysis_table.csv")
    
    # Data Categories and Types
    data_types_vocabulary: list = Field(default_factory=lambda: [
        "Genetic & Genomic Data", "Molecular Data (Omics)", "Biobank Data", "Health Determinants", "Health Workforce Data", "Research Cohorts & Surveys",
        "Patient Summaries", "E-Prescriptions", "E-Dispensations", "Medical Imaging Studies & Reports", "Test & Diagnostic Results", "Discharge Reports, Electronic Health Records (EHRs)", "Medical & Mortality Registry Data", "Clinical Research Data", "Medical Device Data",
        "Device-Generated Health Data", "Wellness App Data", "Administrative & Claims Data","Product & Device Registry Data", "Healthcare Resource & Access Data", "Health Workforce Data",
        "Pathogen Data", "Public Health Registry Data", "Research Cohorts & Surveys"
    ])
    
    data_categories: list = Field(default_factory=lambda: [
        "Omics(includes: Genetic & Genomic Data, Molecular Data (Omics), Biobank Data)", "Demographics(includes: Health Determinants, Health Workforce Data, Research Cohorts & Surveys)",
        "Clinical(includes: Patient Summaries, E-Prescriptions, E-Dispensations, Medical Imaging Studies & Reports, Test & Diagnostic Results, Discharge Reports, Electronic Health Records (EHRs), Medical & Mortality Registry Data, Clinical Research Data, Medical Device Data)",
        "Wellness(includes: Device-Generated Health Data, Wellness App Data)", "Administrative(includes: Administrative & Claims Data,Product & Device Registry Data, Healthcare Resource & Access Data, Health Workforce Data)", 
        "Aggregate(includes: Pathogen Data, Public Health Registry Data, Research Cohorts & Surveys)"
    ])
    
    transparency_levels: list = Field(default_factory=lambda: [
        "High", "Medium", "Low", "Unknown"
    ])
    
    access_methods: list = Field(default_factory=lambda: [
        "API", "Portal", "Request", "Unknown", "None"
    ])
    
    ease_of_access: list = Field(default_factory=lambda: [
        "Easy", "Moderate", "Difficult", "Unknown"
    ])
    
    monetization_models: list = Field(default_factory=lambda: [
        "Subscription", "Free", "Pay-per-use", "Enterprise", "Unclear", "None"
    ])
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global config instance
config = Config()