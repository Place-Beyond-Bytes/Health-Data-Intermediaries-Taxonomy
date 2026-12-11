"""
Health Data Intermediary Analyzer

A modular pipeline that crawls company websites, selects the relevant passages with an LLM and
classifies each organisation on a Value Creation / Value Delivery / Value Capture
taxonomy for health data intermediaries. Every label is backed by a verified quote with its page URL.
"""

__version__ = "1.0.0"
__author__ = "Health Data Analyzer"

from .config import Config
from .models import CompanyData, CrawlResult
from .crawler import HealthDataCrawler, run_crawling_pipeline
from .selector import PassageSelector, run_selection_pipeline
from .slimmer import TextSlimmer, run_text_slimming_pipeline
from .summarizer import TextSummarizer, run_text_summarization_pipeline

__all__ = [
    "Config",
    "CompanyData",
    "CrawlResult",
    "HealthDataCrawler",
    "PassageSelector",
    "TextSlimmer",
    "TextSummarizer",
    "run_crawling_pipeline",
    "run_selection_pipeline",
    "run_text_slimming_pipeline",
    "run_text_summarization_pipeline",
]
