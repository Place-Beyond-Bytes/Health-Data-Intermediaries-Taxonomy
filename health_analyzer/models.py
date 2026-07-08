"""Data models for the health analyzer pipeline."""

from typing import Optional, List
from pydantic import BaseModel, Field, HttpUrl


class CompanyData(BaseModel):
    """Model for company information and crawled data."""
    
    name: str = Field(..., description="Company name")
    url: HttpUrl = Field(..., description="Company website URL")
    country: str = Field(..., description="Country of operation or headquarters")
    domain: str = Field(..., description="Domain name extracted from URL")
    raw_markdown: Optional[str] = Field(None, description="Raw markdown content from crawling")
    slimmed_text: Optional[str] = Field(None, description="Text relevant to analysis fields")
    
    class Config:
        json_encoders = {
            HttpUrl: str
        }


class AnalysisResult(BaseModel):
    """Model for the final analysis results per company."""
    
    company_name: str = Field(..., description="Company name")
    url: str = Field(..., description="Company website URL")
    country: str = Field(default="Unknown", description="Country of operation or headquarters")
    services_provided: str = Field(default="Unknown", description="Core health data services")
    data_types_handled: str = Field(default="Unknown", description="Types of health data handled")
    data_categories_handled: str = Field(default="Unknown", description="Categories of data")
    transparency_level: str = Field(default="Unknown", description="Data practice transparency")
    health_data_transaction_platform: str = Field(default="Unknown", description="Whether the company qualifies as a digital health-data transaction platform")
    data_intermediary: str = Field(default="Unknown", description="Whether the company acts as a data intermediary connecting distinct organizations around health data sharing")
    datasets_available: str = Field(default="Unknown", description="Whether datasets are offered")
    dataset_description: str = Field(default="Unknown", description="Description of available datasets")
    access_methods: str = Field(default="Unknown", description="How to access datasets")
    ease_of_access: str = Field(default="Unknown", description="User-friendliness of access")
    monetisation_model: str = Field(default="Unknown", description="How datasets are monetized")
    clients_and_partners: str = Field(default="Unknown", description="Mentioned partners/clients")
    contact_method: str = Field(default="Unknown", description="Available contact options")
    contact_here: str = Field(default="Unknown", description="Concrete contact information")
    website_check: str = Field(default="Unknown", description="Website quality assessment")
    
    @classmethod
    def get_csv_headers(cls) -> List[str]:
        """Get CSV headers for the analysis results."""
        return [
            "Company Name",
            "URL",
            "Country",
            "Services Provided", 
            "Data Types Handled",
            "Data Categories Handled",
            "Transparency Level",
            "Health-Data Transaction Platform",
            "Data Intermediary",
            "Datasets Available",
            "Dataset Description",
            "Access Methods",
            "Ease of Access",
            "Monetisation Model",
            "Clients and Partners",
            "Contact Method",
            "Contact Here",
            "Website Check"
        ]
    
    def to_csv_row(self) -> List[str]:
        """Convert the analysis result to a CSV row."""
        return [
            self.company_name,
            self.url,
            self.country,
            self.services_provided,
            self.data_types_handled, 
            self.data_categories_handled,
            self.transparency_level,
            self.health_data_transaction_platform,
            self.data_intermediary,
            self.datasets_available,
            self.dataset_description,
            self.access_methods,
            self.ease_of_access,
            self.monetisation_model,
            self.clients_and_partners,
            self.contact_method,
            self.contact_here,
            self.website_check
        ]


class CrawlResult(BaseModel):
    """Model for crawl operation results."""
    
    company_name: str
    url: str
    country: str
    success: bool
    pages_crawled: int = 0
    total_content_length: int = 0
    error_message: Optional[str] = None