"""Web crawler module using Firecrawl API for health data companies."""

import logging
import os
import time
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Set, Tuple
import pandas as pd
from tqdm import tqdm
from firecrawl import FirecrawlApp

from .config import config
from .models import CompanyData, CrawlResult
from .passages import read_jsonl, write_jsonl
from .utils import extract_domain, ensure_output_dir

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
    
    def crawl_company_website(self, company_name: str, url: str, country: str) -> Tuple[CrawlResult, List[Dict[str, Any]]]:
        """Crawl a single company website with strict limits on blog/news content.

        Returns (CrawlResult, pages). `pages` has one dict per page (page_url, title, crawled_at, markdown);
        pages are kept separate so that every later quote can be traced back to its page URL.
        """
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

            # One record per page. The markdown is stored as crawled; cleaning happens at segmentation time.
            crawled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            pages: List[Dict[str, Any]] = []
            seen_urls: Set[str] = set()
            for doc in final_data:
                text_content = doc.get('markdown', '') or ''
                metadata = doc.get('metadata', {}) or {}
                page_url = metadata.get('url') or metadata.get('sourceURL') or ''
                if not text_content.strip() or not page_url or page_url in seen_urls:
                    continue
                seen_urls.add(page_url)
                pages.append({
                    'page_url': page_url,
                    'title': metadata.get('title') or '',
                    'crawled_at': crawled_at,
                    'markdown': text_content,
                })

            total_content_length = sum(len(p['markdown']) for p in pages)
            self.logger.info(f"Successfully crawled {company_name}: {len(pages)} pages, {total_content_length} characters")

            return CrawlResult(
                company_name=company_name,
                url=url,
                success=True,
                country=country,
                pages_crawled=len(pages),
                total_content_length=total_content_length,
                error_message=None
            ), pages
            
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
            ), []
    
    @staticmethod
    def _page_records(company_data: CompanyData) -> List[Dict[str, Any]]:
        """JSONL records of one company: one per page, or one empty record (with the error) if nothing was crawled."""
        base = {
            'company_name': company_data.name,
            'url': str(company_data.url),
            'country': company_data.country or '',
            'domain': company_data.domain,
        }
        if not company_data.pages:
            return [{**base, 'page_url': '', 'title': '', 'crawled_at': '', 'markdown': '',
                     'error': company_data.crawl_error or 'no pages crawled'}]
        return [{**base, **page} for page in company_data.pages]

    def crawl_companies(
        self,
        companies_data: List[Dict[str, str]],
        output_file: Optional[str] = None,
        skip_companies: Optional[Set[str]] = None,
    ) -> List[CompanyData]:
        """Crawl multiple companies from a list of company data.

        If output_file is given, the pages of every company are appended to that JSONL file as soon as the
        company is done, so an interrupted run loses nothing. Companies in skip_companies are not crawled.
        """
        results = []
        skip_companies = skip_companies or set()

        self.logger.info(f"Starting to crawl {len(companies_data)} companies")

        for company_info in tqdm(companies_data, desc="Crawling companies"):
            try:
                company_name = company_info.get('company_name', company_info.get('name', 'Unknown'))
                url = company_info.get('url', company_info.get('website', ''))
                country = company_info.get('country')
                if country is None or pd.isna(country):
                    country = ''

                if company_name in skip_companies:
                    self.logger.info(f"Skipping {company_name} (already crawled)")
                    continue

                if not isinstance(url, str) or not url:
                    self.logger.warning(f"No URL provided for {company_name}")
                    continue

                # Ensure URL has protocol
                if not url.startswith(('http://', 'https://')):
                    url = 'https://' + url

                # Crawl the company website
                crawl_result, pages = self.crawl_company_website(company_name, url, country)

                company_data = CompanyData(
                    name=company_name,
                    url=url,
                    domain=extract_domain(url),
                    country=country,
                    pages=pages,
                    crawl_error=crawl_result.error_message,
                )
                results.append(company_data)

                if output_file:
                    write_jsonl(output_file, self._page_records(company_data), append=True)

                # Add delay between requests
                time.sleep(45)

            except Exception as e:
                self.logger.error(f"Error processing company {company_info}: {e}")
                continue

        self.logger.info(f"Crawling completed for {len(results)} companies")
        return results

    def save_crawled_data(self, companies_data: List[CompanyData], output_file: str = None) -> str:
        """Save crawled data to a JSONL file (one line per page)."""
        if output_file is None:
            ensure_output_dir(config.output_dir)
            output_file = os.path.join(config.output_dir, config.pages_jsonl_filename)

        write_jsonl(output_file, (rec for company in companies_data for rec in self._page_records(company)))
        self.logger.info(f"Crawled pages saved to {output_file}")
        return output_file


def run_crawling_pipeline(companies_csv_file: str, output_file: str = None, resume: bool = False) -> str:
    """
    Run the complete crawling pipeline.

    Args:
        companies_csv_file: Path to CSV file containing company names and URLs
        output_file: Path of the pages.jsonl to write (optional)
        resume: Keep an existing output file and only crawl companies that are not in it yet

    Returns:
        Path to the output file
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting crawling pipeline")

    if output_file is None:
        output_file = os.path.join(config.output_dir, config.pages_jsonl_filename)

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

    skip: Set[str] = set()
    if resume and os.path.exists(output_file):
        skip = {record['company_name'] for record in read_jsonl(output_file)}
        logger.info(f"Resuming: {len(skip)} companies already in {output_file}")
    else:
        write_jsonl(output_file, [])  # start with an empty file

    # Crawl companies (pages are appended to output_file company by company)
    crawler.crawl_companies(companies_data, output_file=output_file, skip_companies=skip)

    logger.info(f"Crawling pipeline completed. Output: {output_file}")
    return output_file


# Standalone execution support
if __name__ == "__main__":
    import argparse
    import sys
    from .utils import setup_logging
    
    def main():
        """Main function for standalone execution."""
        parser = argparse.ArgumentParser(description="Health Data Companies Crawler")
        parser.add_argument("companies_csv", help="CSV file containing company names and URLs")
        parser.add_argument("-o", "--output", help="Output pages.jsonl path")
        parser.add_argument("--resume", action="store_true", help="Only crawl companies that are not yet in the output file")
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
            output_path = run_crawling_pipeline(args.companies_csv, args.output, resume=args.resume)
            print(f"✅ Crawling completed successfully! Output: {output_path}")
            
        except Exception as e:
            print(f"❌ Crawling failed: {e}")
            sys.exit(1)
    
    main()
