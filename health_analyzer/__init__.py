"""
Health Data Companies Analyzer

A modular pipeline for analyzing European health data companies using LLMs.
"""

__version__ = "1.0.0"
__author__ = "Health Data Analyzer"

from .config import Config
from .models import CompanyData, AnalysisResult, CrawlResult
from .crawler import HealthDataCrawler, run_crawling_pipeline
from .slimmer import TextSlimmer, run_text_slimming_pipeline
from .analyzer import TableAnalyzer, run_table_analysis_pipeline

__all__ = [
    "Config",
    "CompanyData", 
    "AnalysisResult",
    "CrawlResult",
    "HealthDataCrawler",
    "TextSlimmer",
    "TableAnalyzer",
    "run_crawling_pipeline",
    "run_text_slimming_pipeline", 
    "run_table_analysis_pipeline"
]