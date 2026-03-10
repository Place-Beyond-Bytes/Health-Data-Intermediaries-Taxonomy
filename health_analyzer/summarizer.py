import logging 
import json 
import time 
from typing import List, Dict, Any, Optional 
import requests 
from tqdm import tqdm 
from langchain_experimental.text_splitter import SemanticChunker 
from langchain_openai.embeddings import OpenAIEmbeddings 
from langchain_community.embeddings import OllamaEmbeddings
from .config import config 
from .models import CompanyData 
from .utils import save_to_csv, load_from_csv, ensure_output_dir


class TextSummarizer:
    """Text summarization processor supporting both OpenAI API and Ollama local models with semantic chunking."""

    def __init__(self, api_key: str = None, base_url: str = None, model: str = None, 
                 use_ollama: bool = False, ollama_model: str = None, ollama_base_url: str = None,
                 use_openai_embeddings: bool = True):
        """Initialize the text summarizer."""
        self.api_key = api_key or config.openai_api_key
        self.base_url = base_url or config.openai_base_url or "https://api.openai.com/v1"
        self.model = model or config.openai_model or "gpt-4.1-mini"
        self.use_ollama = use_ollama or config.use_ollama or False
        self.ollama_model = ollama_model or config.ollama_model or "llama2"
        self.ollama_base_url = ollama_base_url or config.ollama_base_url or "http://localhost:11434"
        self.use_openai_embeddings = use_openai_embeddings
        self.logger = logging.getLogger(__name__)
        
        if self.use_ollama:
            self.logger.info(f"Using Ollama model: {self.ollama_model} at {self.ollama_base_url}")
            # Test Ollama connection
            if not self._test_ollama_connection():
                raise ValueError(f"Ollama connection failed. Make sure Ollama is running at {self.ollama_base_url}")
        
        # Initialize embeddings based on configuration
        if self.use_openai_embeddings:
            if not self.api_key:
                raise ValueError("OpenAI API key is required for OpenAI embeddings")
            if not self._test_openai_connection():
                self.logger.warning("OpenAI API connection test failed, but continuing...")
            
            embeddings = OpenAIEmbeddings(
                openai_api_key=self.api_key,
                openai_api_base=self.base_url
            )
            self.logger.info("Using OpenAI embeddings for semantic chunking")
        else:
            # Use Ollama for embeddings
            embeddings = OllamaEmbeddings(
                model=self.ollama_model,
                base_url=self.ollama_base_url
            )
            self.logger.info(f"Using Ollama embeddings with model: {self.ollama_model}")

        # Initialize SemanticChunker with the appropriate embeddings
        self.text_splitter = SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=98.0
        )
        self.logger.info("Initialized SemanticChunker")

    def _test_openai_connection(self) -> bool:
        """Test connection to OpenAI API."""
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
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

    def _test_ollama_connection(self) -> bool:
        """Test connection to Ollama API."""
        try:
            response = requests.get(
                f"{self.ollama_base_url}/api/tags",
                timeout=10
            )
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [model['name'] for model in models]
                self.logger.info(f"Connected to Ollama. Available models: {model_names}")
                if self.ollama_model not in model_names and f"{self.ollama_model}:latest" not in model_names:
                    self.logger.warning(f"Model {self.ollama_model} not found in available Ollama models")
                return True
            else:
                self.logger.error(f"Failed to connect to Ollama API: {response.status_code} - {response.text}")
                return False
        except Exception as e:
            self.logger.error(f"Cannot connect to Ollama API: {e}")
            return False

    def _create_summarization_prompt(self) -> str:
        """Create the prompt for text summarization."""
        return """You are an expert at summarizing health data company information. Your task is to create a concise summary of the provided text segment. In a later step, your summary will be combined with others to form a comprehensive overview of the company's services and data practices.
    


CRITICAL INSTRUCTIONS:
- Create a clear, summary as continuous text without bullet points or lists
- The summary should function as a slimmed-down version of the original text
- Do NOT produce a standalone or complete summary of the company. Only summarize what is contained in this segment.
- Do NOT infer or assume information not present.
- Keep the summary relavant to key information about:
  * Services and products offered
  * Data types and categories handled
  * Transparency and access methods
  * Monetization model
  * Key clients and partners
  * Contact information
- Use clear, professional language
- Organize information logically
- Remove redundancy while preserving important details

IMPORTANT: Your summary MUST be under 2000 characters.
The following text is one chunk of a larger text containing information that has been scraped from a health data company's website.
Content to summarize:"""

    def _create_semantic_chunks(self, text: str) -> List[str]:
        """Create chunks using SemanticChunker for semantic similarity-based splitting."""
        if not text or len(text.strip()) == 0:
            return []

        self.logger.info(f"Creating semantic chunks for {len(text)} characters")
        chunks = self.text_splitter.split_text(text)
        self.logger.info(f"Created {len(chunks)} semantic chunks")
        return chunks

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
                            "role": "system",
                            "content": (
                                "You are a deterministic summarization engine. "
                                "You NEVER speak conversationally, never greet, "
                                "never give general remarks, never explain. "
                                "You output ONLY the summary text following the user's instructions."
                            )
                        },
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 2000
                }
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=120
                )

                if response.status_code == 200:
                    result = response.json()
                    summary = result['choices'][0]['message']['content'].strip()

                    if len(summary) > 1800:
                        self.logger.warning(f"Summary exceeds 2000 chars ({len(summary)}), truncating...")
                        summary = summary[:3997] + "..."
                    return summary

                else:
                    self.logger.error(f"OpenAI API error: {response.status_code} - {response.text}")
                    if response.status_code == 429:  # Rate limit
                        time.sleep(2 ** attempt)
                        continue
                    elif response.status_code == 401:
                        self.logger.error("Invalid API key")
                        break

            except Exception as e:
                self.logger.error(f"Error calling OpenAI API (attempt {attempt + 1}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

        return None

    def _call_ollama(self, prompt: str, max_retries: int = 3) -> Optional[str]:
        """Call Ollama API with retry logic."""
        for attempt in range(max_retries):
            try:
                payload = {
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,
                        "num_predict": 2000
                    }
                }
                response = requests.post(
                    f"{self.ollama_base_url}/api/generate",
                    json=payload,
                    timeout=120
                )

                if response.status_code == 200:
                    result = response.json()
                    summary = result['response'].strip()

                    if len(summary) > 2000:
                        self.logger.warning(f"Summary exceeds 2000 chars ({len(summary)}), truncating...")
                        summary = summary[:3997] + "..."
                    return summary

                else:
                    self.logger.error(f"Ollama API error: {response.status_code} - {response.text}")
                    if response.status_code == 429:  # Rate limit
                        time.sleep(2 ** attempt)
                        continue

            except Exception as e:
                self.logger.error(f"Error calling Ollama API (attempt {attempt + 1}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

        return None

    def _call_llm(self, prompt: str, max_retries: int = 3) -> Optional[str]:
        """Call the appropriate LLM based on configuration."""
        if self.use_ollama:
            return self._call_ollama(prompt, max_retries)
        else:
            return self._call_openai(prompt, max_retries)

    def summarize_company_text(self, company_name: str, slimmed_text: str) -> str:
        """Summarize text for a single company using semantic chunking."""
        if not slimmed_text or slimmed_text.strip() == "":
            self.logger.warning(f"No slimmed text content for {company_name}")
            return "No content available for summarization"

        self.logger.info(f"Summarizing text for {company_name} ({len(slimmed_text)} chars)")

        chunks = self._create_semantic_chunks(slimmed_text)
        summarized_chunks = []

        for i, chunk_text in enumerate(chunks):
            chunk_size = len(chunk_text)
            self.logger.info(f"Processing chunk {i+1}/{len(chunks)} ({chunk_size} chars)")

            full_prompt = self._create_summarization_prompt() + "\n\n" + chunk_text
            summary = self._call_llm(full_prompt)

            if summary and summary.strip():
                summarized_chunks.append(summary)
                self.logger.info(f"Successfully summarized chunk {i+1} ({len(summary)} chars)")
            else:
                self.logger.warning(f"Empty response for chunk {i+1}, skipping")

            time.sleep(1)

        if len(summarized_chunks) > 1:
            self.logger.info(f"Combining {len(summarized_chunks)} chunk summaries")
            combined = "\n\n".join(summarized_chunks)

            if len(combined) > 40000:
                self.logger.info("Combined summary exceeds 40k chars, creating meta-summary")
                meta_prompt = self._create_summarization_prompt() + "\n\n" + combined
                final_summary = self._call_llm(meta_prompt)
                if final_summary:
                    return final_summary
            return combined

        elif len(summarized_chunks) == 1:
            return summarized_chunks[0]

        else:
            return "Failed to generate summary"

    def process_companies(self, slimmed_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process multiple companies for text summarization."""
        results = []
        self.logger.info(f"Processing {len(slimmed_data)} companies")

        for company in tqdm(slimmed_data, desc="Summarizing company texts"):
            try:
                company_name = company.get('company_name', 'Unknown')
                slimmed_text = company.get('slimmed_text', '')

                summarized_text = self.summarize_company_text(company_name, slimmed_text)

                result = {
                    'company_name': company_name,
                    'url': company.get('url', ''),
                    'country': company.get('country', ''),
                    'domain': company.get('domain', ''),
                    'slimmed_length': len(slimmed_text),
                    'summarized_length': len(summarized_text),
                    'summarized_text': summarized_text,
                    'chunking_method': 'semantic',
                    'llm_provider': 'ollama' if self.use_ollama else 'openai',
                    'llm_model': self.ollama_model if self.use_ollama else self.model,
                    'embedding_provider': 'openai' if self.use_openai_embeddings else 'ollama'
                }
                results.append(result)

            except Exception as e:
                self.logger.error(f"Error processing {company.get('company_name', 'unknown')}: {e}")
                results.append({
                    'company_name': company.get('company_name', 'Unknown'),
                    'url': company.get('url', ''),
                    'country': company.get('country', ''),
                    'domain': company.get('domain', ''),
                    'slimmed_length': len(company.get('slimmed_text', '')),
                    'summarized_length': 0,
                    'summarized_text': f"ERROR: {str(e)}",
                    'chunking_method': 'semantic',
                    'llm_provider': 'ollama' if self.use_ollama else 'openai',
                    'llm_model': self.ollama_model if self.use_ollama else self.model,
                    'embedding_provider': 'openai' if self.use_openai_embeddings else 'ollama'
                })

        return results

    def save_summarized_data(self, summarized_data: List[Dict[str, Any]], output_file: str = None) -> str:
        """Save summarized text data to CSV file."""
        if output_file is None:
            ensure_output_dir(config.output_dir)
            output_file = f"{config.output_dir}/{config.summarized_csv_filename}"

        save_to_csv(summarized_data, output_file)
        self.logger.info(f"Summarized text data saved to {output_file}")
        return output_file

    def load_slimmed_data_and_process(self, slimmed_csv_file: str) -> List[Dict[str, Any]]:
        """Load slimmed data from CSV and process it."""
        df = load_from_csv(slimmed_csv_file)
        if df.empty:
            self.logger.error(f"No data loaded from {slimmed_csv_file}")
            return []

        slimmed_data = df.to_dict('records')
        return self.process_companies(slimmed_data)


# === PIPELINE WRAPPER FUNCTION ===

def run_text_summarization_pipeline(slimmed_csv_file: str, output_file: Optional[str], 
                                  api_key: str = None, use_ollama: bool = False,
                                  ollama_model: str = None, ollama_base_url: str = None,
                                  openai_model: str = None, openai_base_url: str = None,
                                  use_openai_embeddings: bool = True) -> str:
    """
    Runs the full summarization pipeline:
    - Loads data from the slimmed CSV
    - Creates the summarizer (supports both OpenAI and Ollama)
    - Processes company texts
    - Saves summarized output to CSV
    Returns the path of the saved output file.
    """
    import os
    import logging
    logger = logging.getLogger(__name__)
    logger.info("Starting text summarization pipeline")

    # Load data
    df = load_from_csv(slimmed_csv_file)
    slimmed_data = df.to_dict("records")
    logger.info(f"Loaded {len(slimmed_data)} companies from {slimmed_csv_file}")

    # Create summarizer (supports both OpenAI and Ollama)
    summarizer = TextSummarizer(
        api_key=api_key,
        base_url=openai_base_url,
        model=openai_model,
        use_ollama=use_ollama,
        ollama_model=ollama_model,
        ollama_base_url=ollama_base_url,
        use_openai_embeddings=use_openai_embeddings
    )

    # Run summarization
    summarized_data = summarizer.process_companies(slimmed_data)

    # Ensure output path
    if output_file:
        output_path = output_file
    else:
        ensure_output_dir(config.output_dir)
        output_path = os.path.join(config.output_dir, config.summarized_csv_filename)

    # Save results
    save_to_csv(summarized_data, output_path)
    logger.info(f"Saved summarized results to {output_path}")

    return output_path