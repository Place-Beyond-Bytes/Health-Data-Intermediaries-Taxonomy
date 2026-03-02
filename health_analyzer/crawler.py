"""Web crawler module using Firecrawl API for health data companies."""

import logging
import time
import json
from typing import List, Dict, Any, Optional
import pandas as pd
from tqdm import tqdm
from firecrawl import FirecrawlApp

from .config import config
from .models import CompanyData, CrawlResult
from .utils import save_to_csv, extract_domain, clean_text, ensure_output_dir

class HealthDataCrawler:
    """Web crawler for health data companies using Firecrawl API."""
    
    def __init__(self, api_key: str = None):
        """Initialize the crawler."""
        self.api_key = api_key or config.firecrawl_api_key
        self.app = FirecrawlApp(api_key=self.api_key)
        self.logger = logging.getLogger(__name__)
        
        # Define restricted paths and their limits
        self.RESTRICTED_PATHS = {
            '/news/': {'limit': 3},
            '/blog/': {'limit': 3},
            '/articles/': {'limit': 3},
            '/posts/': {'limit': 3},
            '/actualités/': {'limit': 3},
            '/noticias/': {'limit': 3},
            '/nieuws/': {'limit': 3},
            '/neuigkeiten/': {'limit': 3},
            '/stories/': {'limit': 3}
        }
    
    def crawl_company_website(self, company_name: str, url: str, country: str) -> CrawlResult:
        """Crawl a single company website with strict limits on blog/news content."""
        self.logger.info(f"Starting crawl for {company_name}: {url}")
        
        try:
            # Default crawl parameters
            params = {
                "limit": config.max_pages_per_company,
                "maxDepth": 3,
                "allowBackwardLinks": False,
                "allowExternalLinks": False,
                "scrapeOptions": {"formats": ['markdown', "html"]},
            }
            
            # Start crawling
            crawl_result = self.app.crawl_url(url, params=params)
            all_data = crawl_result.get("data", [])
            self.logger.info(f"Initial pages crawled for {company_name}: {len(all_data)}")

            # --- STRICT POST-PROCESSING ---
            # Separate restricted content from regular pages
            restricted_posts = []
            regular_pages = []
            
            for doc in all_data:
                doc_url = doc.get('metadata', {}).get('url', '').lower()
                is_restricted = False
                
                for path in self.RESTRICTED_PATHS:
                    if path in doc_url:
                        is_restricted = True
                        break
                        
                if is_restricted:
                    restricted_posts.append(doc)
                else:
                    regular_pages.append(doc)
            
            # Enforce per-category limits
            final_restricted = []
            for path, rules in self.RESTRICTED_PATHS.items():
                category_posts = [p for p in restricted_posts if path in p.get('metadata', {}).get('url', '').lower()]
                final_restricted.extend(category_posts[:rules['limit']])
                if len(category_posts) > rules['limit']:
                    self.logger.info(f"Enforced limit for {company_name}: Kept {rules['limit']}/{len(category_posts)} from {path}*")
            
            # Combine results (all regular pages + limited restricted content)
            final_data = regular_pages + final_restricted
            self.logger.info(f"Final count for {company_name}: {len(final_data)} (Regular: {len(regular_pages)}, Restricted: {len(final_restricted)})")

            # Combine all markdown content
            all_markdown = []
            for doc in final_data:
                text_content = doc.get('markdown', '')
                if text_content.strip():
                    # Clean the text content
                    cleaned_content = clean_text(text_content)
                    all_markdown.append(cleaned_content)
            
            combined_markdown = '\n\n'.join(all_markdown)
            total_content_length = len(combined_markdown)
            
            self.logger.info(f"Successfully crawled {company_name}: {len(final_data)} pages, {total_content_length} characters")
            
            return CrawlResult(
                company_name=company_name,
                url=url,
                success=True,
                country=country,
                pages_crawled=len(final_data),
                total_content_length=total_content_length,
                error_message=None
            ), combined_markdown
            
        except Exception as e:
            error_msg = f"Error crawling {company_name} ({url}): {str(e)}"
            self.logger.error(error_msg)
            return CrawlResult(
                company_name=company_name,
                url=url,
                country=country,
                success=False,
                pages_crawled=0,
                total_content_length=0,
                error_message=str(e)
            ), ""
    
    def crawl_companies(self, companies_data: List[Dict[str, str]]) -> List[CompanyData]:
        """Crawl multiple companies from a list of company data."""
        results = []
        
        self.logger.info(f"Starting to crawl {len(companies_data)} companies")
        
        for company_info in tqdm(companies_data, desc="Crawling companies"):
            try:
                company_name = company_info.get('company_name', company_info.get('name', 'Unknown'))
                url = company_info.get('url', company_info.get('website', ''))
                country = company_info.get('country')
                
                if not url:
                    self.logger.warning(f"No URL provided for {company_name}")
                    continue
                
                # Ensure URL has protocol
                if not url.startswith(('http://', 'https://')):
                    url = 'https://' + url
                
                # Crawl the company website
                crawl_result, markdown_content = self.crawl_company_website(company_name, url, country)
                
                # Create CompanyData object
                company_data = CompanyData(
                    name=company_name,
                    url=url,
                    domain=extract_domain(url),
                    raw_markdown=markdown_content,
                    country=country
                )
                
                results.append(company_data)
                
                # Add delay between requests
                time.sleep(45)  # Reduced from 65 seconds for better user experience
                
            except Exception as e:
                self.logger.error(f"Error processing company {company_info}: {e}")
                continue
        
        self.logger.info(f"Crawling completed for {len(results)} companies")
        return results
    
    def save_crawled_data(self, companies_data: List[CompanyData], output_file: str = None) -> str:
        """Save crawled data to CSV file."""
        if output_file is None:
            ensure_output_dir(config.output_dir)
            output_file = f"{config.output_dir}/{config.raw_csv_filename}"
        
        # Convert CompanyData objects to dictionaries
        csv_data = []
        for company_data in companies_data:
            csv_data.append({
                'company_name': company_data.name,
                'url': str(company_data.url),
                'country': company_data.country or '',
                'domain': company_data.domain,
                'raw_markdown': company_data.raw_markdown or '',
                'content_length': len(company_data.raw_markdown or '')
            })
        
        save_to_csv(csv_data, output_file)
        self.logger.info(f"Crawled data saved to {output_file}")
        
        return output_file


def run_crawling_pipeline(companies_csv_file: str, output_file: str = None) -> str:
    """
    Run the complete crawling pipeline.
    
    Args:
        companies_csv_file: Path to CSV file containing company names and URLs
        output_file: Path for output file (optional)
    
    Returns:
        Path to the output file
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting crawling pipeline")
    
    # Load companies data
    try:
        df = pd.read_csv(companies_csv_file)
        companies_data = df.to_dict('records')
        logger.info(f"Loaded {len(companies_data)} companies from {companies_csv_file}")
    except Exception as e:
        logger.error(f"Failed to load companies from {companies_csv_file}: {e}")
        raise
    
    # Initialize crawler
    crawler = HealthDataCrawler()
    
    # Crawl companies
    crawled_data = crawler.crawl_companies(companies_data)
    
    # Save results
    output_path = crawler.save_crawled_data(crawled_data, output_file)
    
    logger.info(f"Crawling pipeline completed. Output: {output_path}")
    return output_path


# Standalone execution support
if __name__ == "__main__":
    import argparse
    import sys
    from .utils import setup_logging
    
    def main():
        """Main function for standalone execution."""
        parser = argparse.ArgumentParser(description="Health Data Companies Crawler")
        parser.add_argument("companies_csv", help="CSV file containing company names and URLs")
        parser.add_argument("-o", "--output", help="Output CSV file path")
        parser.add_argument("--api-key", help="Firecrawl API key")
        parser.add_argument("--log-level", default="INFO", help="Logging level")
        
        args = parser.parse_args()
        
        # Setup logging
        setup_logging(args.log_level)
        
        try:
            # Set API key if provided
            if args.api_key:
                config.firecrawl_api_key = args.api_key
            
            # Run crawling pipeline
            output_path = run_crawling_pipeline(args.companies_csv, args.output)
            print(f"✅ Crawling completed successfully! Output: {output_path}")
            
        except Exception as e:
            print(f"❌ Crawling failed: {e}")
            sys.exit(1)
    
    main()
