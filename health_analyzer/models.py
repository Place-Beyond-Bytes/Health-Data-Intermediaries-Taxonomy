"""Data models for the health analyzer pipeline."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, HttpUrl


class CompanyData(BaseModel):
    """Model for company information and crawled data."""
    
    name: str = Field(..., description="Company name")
    url: HttpUrl = Field(..., description="Company website URL")
    country: str = Field(..., description="Country of operation or headquarters")
    domain: str = Field(..., description="Domain name extracted from URL")
    raw_markdown: Optional[str] = Field(None, description="Raw markdown content from crawling")
    slimmed_text: Optional[str] = Field(None, description="Text relevant to analysis fields")
    pages: Optional[List[Dict[str, Any]]] = Field(
        None, description="Crawled pages, one dict per page: page_url, title, crawled_at, markdown"
    )
    crawl_error: Optional[str] = Field(None, description="Error message if the crawl failed")
    
    class Config:
        json_encoders = {
            HttpUrl: str
        }


class CrawlResult(BaseModel):
    """Model for crawl operation results."""
    
    company_name: str
    url: str
    country: str
    success: bool
    pages_crawled: int = 0
    total_content_length: int = 0
    error_message: Optional[str] = None