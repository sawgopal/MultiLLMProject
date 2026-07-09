import os
import logging
from typing import Dict

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
logger = logging.getLogger(__name__)


def get_deepseek_response(prompt: str) -> Dict[str, object]:
    """Call DeepSeek and return a structured response."""
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    api_url = os.environ.get("DEEPSEEK_URL", "https://integrate.api.nvidia.com/v1")
    model_name = os.environ.get("DEEPSEEK_MODEL", "deepseek-ai/deepseek-v4-pro")

    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY is required in .env")

    client = OpenAI(base_url=api_url, api_key=api_key)
    logger.info("DeepSeek request to %s with model %s", api_url, model_name)

    completion = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=1,
        top_p=0.95,
        max_tokens=16384,
        extra_body={"chat_template_kwargs": {"thinking": False}},
        stream=False,
    )

    text = str(completion.choices[0].message.content)
    token_count = None
    usage = getattr(completion, "usage", None)
    if usage and hasattr(usage, "total_tokens"):
        token_count = int(usage.total_tokens)

    return {"text": text, "token_count": token_count}
