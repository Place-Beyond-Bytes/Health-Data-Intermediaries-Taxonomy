import logging
import json
import time
from typing import List, Dict, Any, Optional
import requests
from tqdm import tqdm
from langchain_text_splitters import MarkdownTextSplitter
from .config import config
from .models import CompanyData
from .utils import save_to_csv, load_from_csv, ensure_output_dir


class TextSlimmer:
    """Text slimming processor using OpenAI API for extracting relevant content."""

    def __init__(self, api_key: str = None, base_url: str = None, model: str = None):
        """Initialize the text slimmer."""
        self.api_key = api_key or config.openai_api_key
        self.base_url = base_url or config.openai_base_url or "https://api.openai.com/v1"
        self.model = model or config.openai_model or "gpt-3.5-turbo"
        self.logger = logging.getLogger(__name__)
        
        if not self.api_key:
            raise ValueError("OpenAI API key is required")

        # Initialize MarkdownTextSplitter with appropriate chunk sizes
        self.text_splitter = MarkdownTextSplitter(
            chunk_size=16000,  # Target chunk size
            chunk_overlap= 0 
        )

        # Test connection to OpenAI API
        if not self._test_connection():
            self.logger.warning("OpenAI API connection test failed, but continuing...")

    def _test_connection(self) -> bool:
        """Test connection to OpenAI API."""
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            # Use a simple models list request to test connection
            response = requests.get(
                f"{self.base_url}/models",
                headers=headers,
                timeout=10
            )
            
            if response.status_code == 200:
                self.logger.info(f"Connected to OpenAI API. Using model: {self.model}")
                return True
            else:
                self.logger.error(f"Failed to connect to OpenAI API: {response.status_code} - {response.text}")
                return False
                
        except Exception as e:
            self.logger.error(f"Cannot connect to OpenAI API: {e}")
            return False

    def _create_slimming_prompt(self) -> str:
        """Create the prompt for text slimming."""
        return """You are an expert for removing irrelevant text from a document. Your ONLY task is to extract relevant text segments from website content.

CRITICAL INSTRUCTIONS:
Return ONLY the extracted text segments
DO NOT add explanations, commentary, or analysis
Keep the original wording exactly as it appears
Simply remove irrelevant content

Keep text related to these health data company topics:
- Services Provided (health data related)
- Data Types & Categories Handled
- Transparency Level
- Dataset Services
- Monetisation Model
- Clients and Partners
- Contact Methods and Links
- Technical/Business Information

REMOVE: Marketing fluff, news/blogs, careers, policies, navigation, headers/footers

IMPORTANT: Your response should contain ONLY the unchanged relevant text segments, nothing else.

Content to analyze:"""

    def _create_markdown_chunks(self, text: str) -> List[str]:
        """
        Create chunks using LangChain's MarkdownTextSplitter.
        Returns list of chunk texts.
        """
        if not text or len(text.strip()) == 0:
            return []

        self.logger.info(f"Creating markdown chunks for {len(text)} characters")
        
        try:
            chunks = self.text_splitter.split_text(text)
            self.logger.info(f"Created {len(chunks)} markdown chunks")
            return chunks
        except Exception as e:
            self.logger.error(f"Error splitting markdown text: {e}")
            # Fallback: split by approximate size if markdown splitting fails
            if len(text) > 16000:
                return [text[i:i+16000] for i in range(0, len(text), 16000)]
            else:
                return [text]

    def _call_openai(self, prompt: str, max_retries: int = 3) -> Optional[str]:
        """Call OpenAI API with retry logic."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        for attempt in range(max_retries):
            try:
                payload = {
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "temperature": 0.1,
                    "max_tokens": 3000
                }

                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=120
                )

                if response.status_code == 200:
                    result = response.json()
                    return result['choices'][0]['message']['content'].strip()
                else:
                    self.logger.error(f"OpenAI API error: {response.status_code} - {response.text}")
                    if response.status_code == 429:  # Rate limit
                        time.sleep(2 ** attempt)  # Exponential backoff
                        continue
                    elif response.status_code == 401:  # Unauthorized
                        self.logger.error("Invalid API key")
                        break

            except Exception as e:
                self.logger.error(f"Error calling OpenAI API (attempt {attempt + 1}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff

        return None

    def slim_company_text(self, company_data: CompanyData) -> str:
        """Slim down text for a single company using markdown chunking."""
        if not company_data.raw_markdown:
            self.logger.warning(f"No raw markdown content for {company_data.name}")
            return "No content available for analysis"

        content = company_data.raw_markdown
        self.logger.info(f"Slimming text for {company_data.name} ({len(content)} chars)")

        # Create markdown chunks
        chunks = self._create_markdown_chunks(content)
        slimmed_chunks = []

        for i, chunk_text in enumerate(chunks):
            chunk_size = len(chunk_text)
            self.logger.info(f"Processing chunk {i+1}/{len(chunks)} ({chunk_size} chars)")

            # Create full prompt for this chunk
            full_prompt = self._create_slimming_prompt() + "\n\n" + chunk_text

            # Call OpenAI API for this chunk
            slimmed_chunk = self._call_openai(full_prompt)
            if slimmed_chunk and slimmed_chunk.strip():
                slimmed_chunks.append(slimmed_chunk)
                self.logger.info(f"Successfully processed chunk {i+1}")
            else:
                self.logger.warning(f"Empty response for chunk {i+1}, using original content")
                # Use a portion of original content as fallback
                slimmed_chunks.append(chunk_text[:1000] + "...")

            # Add small delay between chunk requests to avoid rate limits
            time.sleep(1)

        # Merge all chunks
        merged_text = "\n\n".join(slimmed_chunks)
        self.logger.info(f"Completed: {len(content)} -> {len(merged_text)} chars")
        return merged_text

    def process_companies(self, companies_data: List[CompanyData]) -> List[Dict[str, Any]]:
        """Process multiple companies for text slimming."""
        results = []
        self.logger.info(f"Processing {len(companies_data)} companies")

        for company_data in tqdm(companies_data, desc="Slimming company texts"):
            try:
                slimmed_text = self.slim_company_text(company_data)
                result = {
                    'company_name': company_data.name,
                    'url': str(company_data.url),
                    'country': company_data.country or '',
                    'domain': company_data.domain,
                    'original_length': len(company_data.raw_markdown or ""),
                    'slimmed_length': len(slimmed_text),
                    'slimmed_text': slimmed_text,
                    'chunking_method': 'markdown'
                }
                results.append(result)
            except Exception as e:
                self.logger.error(f"Error processing {company_data.name}: {e}")
                results.append({
                    'company_name': company_data.name,
                    'url': str(company_data.url),
                    'country': company_data.country or '',
                    'domain': company_data.domain,
                    'original_length': len(company_data.raw_markdown or ""),
                    'slimmed_length': 0,
                    'slimmed_text': f"ERROR: {str(e)}",
                    'chunking_method': 'markdown'
                })

        return results

    def save_slimmed_data(self, slimmed_data: List[Dict[str, Any]], output_file: str = None) -> str:
        """Save slimmed text data to CSV file."""
        if output_file is None:
            ensure_output_dir(config.output_dir)
            output_file = f"{config.output_dir}/{config.slimmed_csv_filename}"
        
        save_to_csv(slimmed_data, output_file)
        self.logger.info(f"Slimmed text data saved to {output_file}")
        return output_file

    def load_raw_data_and_process(self, raw_csv_file: str) -> List[Dict[str, Any]]:
        """Load raw data from CSV and process it."""
        df = load_from_csv(raw_csv_file)
        if df.empty:
            self.logger.error(f"No data loaded from {raw_csv_file}")
            return []

        # Convert DataFrame to CompanyData objects
        companies_data = []
        for _, row in df.iterrows():
            try:
                company_data = CompanyData(
                    name=row['company_name'],
                    url=row['url'],
                    country=row.get('country', ''),
                    domain=row.get('domain', ''),
                    raw_markdown=row.get('raw_markdown', '')
                )
                companies_data.append(company_data)
            except Exception as e:
                self.logger.error(f"Error creating CompanyData for row {row.get('company_name', 'unknown')}: {e}")

        # Process companies
        return self.process_companies(companies_data)


def run_text_slimming_pipeline(raw_csv_file: str, output_file: str = None, api_key: str = None) -> str:
    """
    Run the complete text slimming pipeline.

    Args:
        raw_csv_file: Path to the raw crawled data CSV
        output_file: Path for output file (optional)
        api_key: OpenAI API key (optional)

    Returns:
        Path to the output file
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting text slimming pipeline")

    # Initialize slimmer
    slimmer = TextSlimmer(api_key=api_key)

    # Load and process data
    slimmed_data = slimmer.load_raw_data_and_process(raw_csv_file)

    # Save results
    output_path = slimmer.save_slimmed_data(slimmed_data, output_file)
    logger.info(f"Text slimming pipeline completed. Output: {output_path}")
    return output_path


# Fallback to RecursiveCharacterTextSplitter if markdown splitting has issues
class SimpleTextSlimmer(TextSlimmer):
    """Simplified version that uses RecursiveCharacterTextSplitter as fallback."""

    def __init__(self, api_key: str = None, base_url: str = None, model: str = None):
        """Initialize with RecursiveCharacterTextSplitter."""
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        
        super().__init__(api_key, base_url, model)
        
        # Use RecursiveCharacterTextSplitter as fallback
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=16000,
            chunk_overlap=500
        )


# Standalone execution support
if __name__ == "__main__":
    import argparse
    import sys
    from .utils import setup_logging

    def main():
        """Main function for standalone execution."""
        parser = argparse.ArgumentParser(description="Health Data Companies Text Slimmer")
        parser.add_argument("raw_csv", help="CSV file containing raw crawled data")
        parser.add_argument("--api-key", required=True, help="OpenAI API key")
        parser.add_argument("-o", "--output", help="Output CSV file path")
        parser.add_argument("--openai-url", help="OpenAI base URL")
        parser.add_argument("--openai-model", help="OpenAI model name")
        parser.add_argument("--log-level", default="INFO", help="Logging level")
        parser.add_argument("--simple-chunking", action="store_true", 
                          help="Use RecursiveCharacterTextSplitter instead of MarkdownTextSplitter")
        
        args = parser.parse_args()

        # Setup logging
        setup_logging(args.log_level)

        try:
            # Use simple chunking if requested
            if args.simple_chunking:
                slimmer = SimpleTextSlimmer(api_key=args.api_key)
                print("Using RecursiveCharacterTextSplitter mode")
            else:
                slimmer = TextSlimmer(api_key=args.api_key)
                print("Using MarkdownTextSplitter mode")

            # Override config if provided
            if args.openai_url:
                slimmer.base_url = args.openai_url
            if args.openai_model:
                slimmer.model = args.openai_model

            # Load and process data
            df = load_from_csv(args.raw_csv)
            companies_data = []
            for _, row in df.iterrows():
                company_data = CompanyData(
                    name=row['company_name'],
                    url=row['url'],
                    country=row.get('country', ''),
                    domain=row.get('domain', ''),
                    raw_markdown=row.get('raw_markdown', '')
                )
                companies_data.append(company_data)

            slimmed_data = slimmer.process_companies(companies_data)
            output_path = slimmer.save_slimmed_data(slimmed_data, args.output)
            
            print(f"✅ Text slimming completed successfully! Output: {output_path}")

        except Exception as e:
            print(f"❌ Text slimming failed: {e}")
            sys.exit(1)

    main()