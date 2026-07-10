"""Table analyzer module using DeepSeek v4 Flash model for final structured data extraction."""

import logging
import json
import time
import csv
import os
from typing import List, Dict, Any, Optional
import pandas as pd
from tqdm import tqdm
from openai import OpenAI

from .config import config
from .models import AnalysisResult
from .utils import save_to_csv, load_from_csv, ensure_output_dir


class TableAnalyzer:
    """Analyzer for extracting structured data using DeepSeek v4 Flash."""
    
    def __init__(self, api_key: str = None):
        """Initialize the table analyzer."""
        self.api_key = api_key or config.academic_cloud_api_key
        # Initialize OpenAI client with Academic Cloud base URL
        self.client = OpenAI(
            api_key=self.api_key,
            base_url= config.academic_cloud_base_url
        )
        self.logger = logging.getLogger(__name__)
    
    def _create_analysis_prompt(self) -> str:
        """Create the prompt for structured data extraction."""
        return f"""
You are an expert analyst of European health data companies. Your task is to extract structured information from company website content and format it into exactly 16 specific fields.

**CRITICAL INSTRUCTIONS:**
1. Extract information for ALL 16 fields listed below
2. Use ONLY the controlled vocabularies provided for certain fields
3. If information is not available, use "Unknown" or "None" as appropriate
4. Be concise but comprehensive in your responses
5. Focus on health data services, not general IT services
6. Do it in English

**The 16 required fields and their specifications:**

1. **Company Name** - Extract from content; fallback to domain name if missing

2. **Services Provided** - Summarize core services related to health data (max 200 chars)

3. **Data Types Handled** - Use ONLY these terms: {', '.join(config.data_types_vocabulary)}

4. **Data Categories Handled** - Use ONLY these categories: {', '.join(config.data_categories)}

5. **Transparency Level** - Use ONLY: {', '.join(config.transparency_levels)}

6. **Health-Data Transaction Platform** - Determine whether the platform qualifies as a digital transaction platform based on the following definition: Digital transaction platforms are intermediaries or online marketplaces that enable people or organizations to exchange, buy, sell, or access goods, services, or information. For this taxonomy, the exchanged object should be health data or access to health data between independent ecosystem actors. Base your assessment only on the available evidence. If the platform qualifies, return "Yes". If it does not qualify, return "No" and briefly explain why. If the available information is insufficient to determine whether the platform qualifies, return "Insufficient information".

7. **Data Intermediary** - Classify whether the company acts as a data intermediary, meaning it operates a digital platform that enables, facilitates, or brokers the sharing or exchange of health data between distinct organizations, including data exchanges, secure data platforms, and Trusted Research Environments (TREs) where multiple organizations can upload, access, or work with health datasets, the defining feature being that the platform's role is to connect separate parties around data sharing rather than to serve a single customer's own purposes; mark "No" if the company only handles data on behalf of a single customer, under that customer's instructions, for that customer's own use (data processor), or if it only manages data within its own organization (e.g., an internal data lake) with no sharing between distinct external parties; mark "Unclear" if the scraped text describes health-data activity but does not make clear whether the platform connects separate parties or only serves one; and output ONLY one of: Yes, No, or Unclear.

8. **Datasets Available** - Classify whether the company sells, licenses, or provides access to datasets containing health-related data as an explicit service, where external parties can directly work with such datasets. Use ONLY: Yes, No, Unclear

9. **Dataset Description** - Brief summary of dataset service provided by the company(max 200 chars, "Unknown" if none)

10. **Access Methods** - Use ONLY: {', '.join(config.access_methods)}

11. **Ease of Access** - Use ONLY: {', '.join(config.ease_of_access)}

12. **Monetisation Model** - Use ONLY: {', '.join(config.monetization_models)}

13. **Clients and Partners** - List mentioned partners/clients (max 200 chars, "Unknown" if none)

14. **Contact Method** - Use ONLY: Email, Form, Phone, None (can combine with commas)

15. **Contact Here** - Concrete email addresses or contact links ("Unknown" if none)

16. **Website Check** - Assess if website is up-to-date and contains health data service info: Good, Average, Poor, Unknown

**Output Format:**
Respond with ONLY a JSON object containing all 16 fields exactly as specified above. No additional text or explanation.

Example format:
{{
  "company_name": "Example Health Data Co",
  "services_provided": "EHR data analytics and patient data management platforms",
  "data_types_handled": "EHRs, Device Data, Lab Results",
  "data_categories_handled": "Clinical, Demographics",
  "transparency_level": "High",
  "health_data_transaction_platform": "Yes",
  "data_intermediary": "Yes",
  "datasets_available": "Yes", 
  "dataset_description": "Anonymized patient records with clinical outcomes",
  "access_methods": "API, Portal",
  "ease_of_access": "Moderate",
  "monetisation_model": "Subscription",
  "clients_and_partners": "NHS, Roche, local hospitals",
  "contact_method": "Email, Form",
  "contact_here": "data@example.com",
  "website_check": "Good"
}}

Now analyze this company's content:
"""
    
    def _call_deepseek(self, prompt: str, max_retries: int = 3) -> Optional[str]:
        """Call DeepSeek v4 Flash API with retry logic."""
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model="deepseek-v4-flash",  # DeepSeek v4 Flash model
                    messages=[
                        {
                            "role": "system", 
                            "content": "You are an expert at analyzing health data companies and extracting structured information. Always respond with valid JSON only."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.1,
                    max_tokens=1500
                )
                
                return response.choices[0].message.content.strip()
                
            except Exception as e:
                self.logger.error(f"Error calling DeepSeek API (attempt {attempt + 1}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                    
        return None
    
    def _parse_deepseek_response(self, response: str, company_name: str, url: str) -> AnalysisResult:
        """Parse DeepSeek response into AnalysisResult object."""
        try:
            # Try to extract JSON from response
            response = response.strip()
            
            # Handle cases where response might have extra text
            if response.startswith('```json'):
                response = response[7:]
            if response.endswith('```'):
                response = response[:-3]
            
            # Parse JSON
            data = json.loads(response)
            
            # Create AnalysisResult with validation
            return AnalysisResult(
                company_name=data.get('company_name', company_name),
                url=url,  # Always use the original URL from the pipeline
                country=data.get('country', 'Unknown'),
                services_provided=data.get('services_provided', 'Unknown'),
                data_types_handled=data.get('data_types_handled', 'Unknown'),
                data_categories_handled=data.get('data_categories_handled', 'Unknown'),
                transparency_level=data.get('transparency_level', 'Unknown'),
                health_data_transaction_platform=data.get('health_data_transaction_platform', 'Unknown'),
                data_intermediary=data.get('data_intermediary', 'Unknown'),
                datasets_available=data.get('datasets_available', 'Unknown'),
                dataset_description=data.get('dataset_description', 'Unknown'),
                access_methods=data.get('access_methods', 'Unknown'),
                ease_of_access=data.get('ease_of_access', 'Unknown'),
                monetisation_model=data.get('monetisation_model', 'Unknown'),
                clients_and_partners=data.get('clients_and_partners', 'Unknown'),
                contact_method=data.get('contact_method', 'Unknown'),
                contact_here=data.get('contact_here', 'Unknown'),
                website_check=data.get('website_check', 'Unknown')
            )
            
        except json.JSONDecodeError as e:
            self.logger.error(f"Failed to parse JSON response for {company_name}: {e}")
            self.logger.error(f"Response was: {response}")
            return self._create_error_result(company_name, url, "JSON parsing error")
            
        except Exception as e:
            self.logger.error(f"Error parsing response for {company_name}: {e}")
            return self._create_error_result(company_name, url, str(e))
    
    def _create_error_result(self, company_name: str, url: str, error_msg: str) -> AnalysisResult:
        """Create an AnalysisResult with error information."""
        return AnalysisResult(
            company_name=company_name,
            url=url,  # Include the URL in error results too
            country="Unknown",
            services_provided=f"ERROR: {error_msg}",
            data_types_handled="Unknown",
            data_categories_handled="Unknown",
            transparency_level="Unknown",
            health_data_transaction_platform="Unknown",
            data_intermediary="Unknown",
            datasets_available="Unknown",
            dataset_description="Unknown",
            access_methods="Unknown",
            ease_of_access="Unknown",
            monetisation_model="Unknown",
            clients_and_partners="Unknown",
            contact_method="Unknown",
            contact_here="Unknown",
            website_check="Unknown"
        )
    
    def analyze_company(self, company_name: str, url: str, slimmed_text: str) -> AnalysisResult:
        """Analyze a single company's slimmed text."""
        self.logger.info(f"Analyzing {company_name}")
        
        if not slimmed_text or slimmed_text.startswith("ERROR"):
            self.logger.warning(f"No valid content for {company_name}")
            return self._create_error_result(company_name, url, "No valid content")
        
        # Create full prompt
        full_prompt = self._create_analysis_prompt() + "\n\n" + slimmed_text
        
        # Call DeepSeek
        response = self._call_deepseek(full_prompt)
        
        if response:
            result = self._parse_deepseek_response(response, company_name, url)
            self.logger.info(f"Successfully analyzed {company_name}")
            return result
        else:
            self.logger.error(f"Failed to get response for {company_name}")
            return self._create_error_result(company_name, url, "API call failed")
    
    def process_companies(self, slimmed_data: List[Dict[str, Any]]) -> List[AnalysisResult]:
        """Process multiple companies for final analysis."""
        results = []
        
        self.logger.info(f"Analyzing {len(slimmed_data)} companies")
        
        for company_data in tqdm(slimmed_data, desc="Analyzing companies"):
            try:
                company_name = company_data['company_name']
                url = company_data.get('url', 'Unknown')  # Get URL from input data
                slimmed_text = company_data.get('summarized_text', '')
                
                result = self.analyze_company(company_name, url, slimmed_text)
                results.append(result)
                
                # Add delay between API calls
                time.sleep(1)
                
            except Exception as e:
                self.logger.error(f"Error processing company {company_data.get('company_name', 'unknown')}: {e}")
                # Add error result
                error_result = self._create_error_result(
                    company_data.get('company_name', 'Unknown'),
                    company_data.get('url', 'Unknown'),  # Include URL in error
                    str(e)
                )
                results.append(error_result)
        
        self.logger.info(f"Analysis completed for {len(results)} companies")
        return results
    
    def save_final_table(self, analysis_results: List[AnalysisResult], output_file: str = None) -> str:
        """Save final analysis results to CSV file."""
        if output_file is None:
            ensure_output_dir(config.output_dir)
            output_file = f"{config.output_dir}/{config.final_csv_filename}"
        
        # Convert results to CSV format
        csv_data = []
        for result in analysis_results:
            csv_data.append(result.to_csv_row())
        
        # Write CSV with proper headers
        ensure_output_dir(os.path.dirname(output_file))
        
        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            
            # Write headers
            writer.writerow(AnalysisResult.get_csv_headers())
            
            # Write data
            writer.writerows(csv_data)
        
        self.logger.info(f"Final analysis table saved to {output_file}")
        return output_file
    
    def load_slimmed_data_and_analyze(self, slimmed_csv_file: str) -> List[AnalysisResult]:
        """Load slimmed data from CSV and analyze it."""
        df = load_from_csv(slimmed_csv_file)
        
        if df.empty:
            self.logger.error(f"No data loaded from {slimmed_csv_file}")
            return []
        
        # Convert DataFrame to list of dictionaries
        slimmed_data = df.to_dict('records')
        
        # Process companies
        return self.process_companies(slimmed_data)


def run_table_analysis_pipeline(slimmed_csv_file: str, output_file: str = None) -> str:
    """
    Run the complete table analysis pipeline.
    
    Args:
        slimmed_csv_file: Path to the slimmed text data CSV
        output_file: Path for output file (optional)
    
    Returns:
        Path to the output file
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting table analysis pipeline")
    
    # Initialize analyzer
    analyzer = TableAnalyzer()
    
    # Load and analyze data
    analysis_results = analyzer.load_slimmed_data_and_analyze(slimmed_csv_file)
    
    # Save results
    output_path = analyzer.save_final_table(analysis_results, output_file)
    
    logger.info(f"Table analysis pipeline completed. Output: {output_path}")
    return output_path


# Standalone execution support
if __name__ == "__main__":
    import argparse
    import sys
    from .utils import setup_logging
    
    def main():
        """Main function for standalone execution."""
        parser = argparse.ArgumentParser(description="Health Data Companies Table Analyzer")
        parser.add_argument("slimmed_csv", help="CSV file containing slimmed text data")
        parser.add_argument("-o", "--output", help="Output CSV file path")
        parser.add_argument("--api-key", help="Academic Cloud API key")
        parser.add_argument("--log-level", default="INFO", help="Logging level")
        
        args = parser.parse_args()
        
        # Setup logging
        setup_logging(args.log_level)
        
        try:
            # Set API key if provided
            if args.api_key:
                config.academic_cloud_api_key = args.api_key
            
            # Run analysis pipeline
            output_path = run_table_analysis_pipeline(args.slimmed_csv, args.output)
            print(f"✅ Table analysis completed successfully! Output: {output_path}")
            
        except Exception as e:
            print(f"❌ Table analysis failed: {e}")
            sys.exit(1)
    
    main()