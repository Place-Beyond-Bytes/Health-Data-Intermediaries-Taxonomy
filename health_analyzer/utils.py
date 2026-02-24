"""Utility functions for the health analyzer pipeline."""

import logging
import os
import csv
import re
from typing import List, Dict, Any
from urllib.parse import urlparse
import pandas as pd


def setup_logging(log_level: str = "INFO", log_file: str = None) -> logging.Logger:
    """Set up logging configuration."""
    logger = logging.getLogger("health_analyzer")
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def extract_domain(url: str) -> str:
    """Extract domain name from URL."""
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        # Remove 'www.' prefix if present
        if domain.startswith('www.'):
            domain = domain[4:]
        return domain
    except Exception:
        return url


def clean_text(text: str) -> str:
    """Clean and normalize text content."""
    if not text:
        return ""
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove markdown artifacts
    text = re.sub(r'#+\s*', '', text)  # Headers
    text = re.sub(r'\*+', '', text)    # Bold/italic markers
    text = re.sub(r'`+', '', text)     # Code markers
    
    # Clean up special characters
    text = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)\/\@]', ' ', text)
    
    return text.strip()


def ensure_output_dir(output_dir: str) -> None:
    """Ensure output directory exists."""
    os.makedirs(output_dir, exist_ok=True)


def save_to_csv(data: List[Dict[str, Any]], filepath: str, headers: List[str] = None) -> None:
    """Save data to CSV file."""
    if not data:
        logging.warning(f"No data to save to {filepath}")
        return
    
    ensure_output_dir(os.path.dirname(filepath))
    
    with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
        if headers is None:
            headers = list(data[0].keys())
        
        writer = csv.DictWriter(csvfile, fieldnames=headers)
        writer.writeheader()
        writer.writerows(data)
    
    logging.info(f"Saved {len(data)} records to {filepath}")


def load_from_csv(filepath: str) -> pd.DataFrame:
    """Load data from CSV file."""
    try:
        df = pd.read_csv(filepath, encoding='utf-8')
        logging.info(f"Loaded {len(df)} records from {filepath}")
        return df
    except Exception as e:
        logging.error(f"Failed to load CSV from {filepath}: {e}")
        return pd.DataFrame()


def validate_url(url: str) -> bool:
    """Validate if URL format is correct."""
    url_pattern = re.compile(
        r'^https?://'  # http:// or https://
        r'(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,6}\.?|'  # domain...
        r'localhost|'  # localhost...
        r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})'  # ...or ip
        r'(?::\d+)?'  # optional port
        r'(?:/?|[/?]\S+)$', re.IGNORECASE)
    
    return url_pattern.match(url) is not None


def chunk_list(lst: List[Any], chunk_size: int) -> List[List[Any]]:
    """Split list into chunks of specified size."""
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]


def truncate_text(text: str, max_length: int = 10000) -> str:
    """Truncate text to maximum length while preserving word boundaries."""
    if len(text) <= max_length:
        return text
    
    # Find the last space before max_length
    truncated = text[:max_length]
    last_space = truncated.rfind(' ')
    
    if last_space > max_length * 0.8:  # If we can keep most of the text
        return truncated[:last_space] + "..."
    else:
        return truncated + "..."