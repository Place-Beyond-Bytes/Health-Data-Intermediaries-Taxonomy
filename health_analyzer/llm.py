"""Small helper around the Academic Cloud (OpenAI-compatible) chat endpoint, shared by the selection and
classification stages."""

import logging
import time
from typing import Optional

from openai import OpenAI

from .config import config


def make_client(api_key: Optional[str] = None) -> OpenAI:
    """OpenAI-compatible client for the Academic Cloud endpoint."""
    return OpenAI(api_key=api_key or config.academic_cloud_api_key, base_url=config.academic_cloud_base_url)


def chat_completion(
    client: OpenAI,
    prompt: str,
    system: str,
    max_tokens: int,
    max_retries: int = 3,
    logger: Optional[logging.Logger] = None,
    temperature: float = 0.1,
) -> Optional[str]:
    """One chat call with retries and exponential backoff. Returns the stripped content, or None on failure."""
    logger = logger or logging.getLogger(__name__)
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=config.academic_cloud_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            choice = response.choices[0]
            content = choice.message.content

            if not content or not content.strip():
                # Reasoning models can spend the whole token budget on thinking and return no content.
                logger.error(
                    f"Empty response from {config.academic_cloud_model} (attempt {attempt + 1}): "
                    f"finish_reason={choice.finish_reason!r}, max_tokens={max_tokens}"
                )
                continue

            return content.strip()

        except Exception as e:
            logger.error(f"Error calling {config.academic_cloud_model} (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)

    return None
