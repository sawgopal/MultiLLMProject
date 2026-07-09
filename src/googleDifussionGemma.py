import json
import os
import logging
from typing import Any, Dict, List

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def _extract_gemma_text(response_json: Dict[str, Any]) -> str:
    if "messages" in response_json and isinstance(response_json["messages"], list):
        contents: List[str] = []
        for message in response_json["messages"]:
            if isinstance(message, dict) and message.get("content"):
                contents.append(str(message["content"]))
        return "\n\n".join(contents)

    if "choices" in response_json and isinstance(response_json["choices"], list):
        contents = []
        for choice in response_json["choices"]:
            if isinstance(choice, dict):
                message = choice.get("message") or choice.get("delta")
                if isinstance(message, dict) and message.get("content"):
                    contents.append(str(message["content"]))
        return "\n\n".join(contents)

    return json.dumps(response_json, indent=2)


def get_gemma_response(prompt: str) -> Dict[str, object]:
    """Call Google Gemma/Gemini endpoint and return a parsed response with token count if available."""
    api_key = os.environ.get("GEMMA_API_KEY")
    api_url = os.environ.get("GEMMA_URL", "https://integrate.api.nvidia.com/v1/chat/completions")
    model_name = os.environ.get("GEMMA_MODEL", "google/diffusiongemma-26b-a4b-it")

    if not api_key:
        raise ValueError("GEMMA_API_KEY is required in .env")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4096,
        "temperature": 1.0,
        "top_p": 0.95,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": True},
    }

    logger.info("Gemma request to %s with model %s", api_url, model_name)
    response = requests.post(api_url, headers=headers, json=payload, timeout=120)
    response.raise_for_status()

    data = response.json()
    text = _extract_gemma_text(data)
    token_count = None
    if isinstance(data, dict) and "usage" in data and isinstance(data["usage"], dict):
        token_count = data["usage"].get("total_tokens")

    return {"text": text, "token_count": token_count}

