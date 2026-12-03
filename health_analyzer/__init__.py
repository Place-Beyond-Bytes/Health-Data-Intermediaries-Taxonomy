"""
Health Data Intermediary Analyzer

A modular pipeline that crawls company websites, condenses the text with LLMs and
classifies each organisation on a Value Creation / Value Delivery / Value Capture
taxonomy for health data intermediaries.
"""

__version__ = "1.0.0"
__author__ = "Health Data Analyzer"

from .config import Config
from .models import CompanyData, CrawlResult
from .crawler import HealthDataCrawler, run_crawling_pipeline
from .slimmer import TextSlimmer, run_text_slimming_pipeline
from .summarizer import TextSummarizer, run_text_summarization_pipeline

__all__ = [
    "Config",
    "CompanyData",
    "CrawlResult",
    "HealthDataCrawler",
    "TextSlimmer",
    "TextSummarizer",
    "run_crawling_pipeline",
    "run_text_slimming_pipeline",
    "run_text_summarization_pipeline",
]
