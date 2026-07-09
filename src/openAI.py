import os
import logging
from typing import Dict

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
logger = logging.getLogger(__name__)


def get_openai_response(prompt: str) -> Dict[str, object]:
    """Call OpenAI-compatible endpoint and return a structured response."""
    api_key = os.environ.get("OPENAI_API_KEY")
    api_url = os.environ.get("OPENAI_URL", "https://integrate.api.nvidia.com/v1")
    model_name = os.environ.get("OPENAI_MODEL", "openai/gpt-oss-120b")

    if not api_key:
        raise ValueError("OPENAI_API_KEY is required in .env")

    client = OpenAI(base_url=api_url, api_key=api_key)
    logger.info("OpenAI request to %s with model %s", api_url, model_name)

    completion = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=1,
        top_p=1,
        max_tokens=4096,
        stream=False,
    )

    reasoning = getattr(completion.choices[0].message, "reasoning_content", None)
    response_text = ""
    if reasoning:
        response_text += f"Reasoning:\n{reasoning}\n\n"
    response_text += str(completion.choices[0].message.content)

    token_count = None
    usage = getattr(completion, "usage", None)
    if usage and hasattr(usage, "total_tokens"):
        token_count = int(usage.total_tokens)

    return {"text": response_text, "token_count": token_count}
