import concurrent.futures
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import streamlit as st
from dotenv import load_dotenv

from deepseek import get_deepseek_response
from googleDifussionGemma import get_gemma_response
from openAI import get_openai_response

load_dotenv()

LOG_PATH = os.path.join("logs", "application.log")
LOG_DIR = os.path.dirname(LOG_PATH)
if LOG_DIR and not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


@dataclass
class ModelResult:
    name: str
    response: str
    duration_seconds: float
    error: Optional[str] = None
    token_count: Optional[int] = None


def run_model(name: str, fn, prompt: str) -> ModelResult:
    start_time = time.perf_counter()
    try:
        logger.info("Calling %s with prompt: %s", name, prompt)
        result = fn(prompt)
        duration = time.perf_counter() - start_time
        logger.info("%s completed in %.2fs", name, duration)
        token_count = None
        if isinstance(result, dict):
            text = result.get("text", "")
            token_count = result.get("token_count")
        else:
            text = str(result)
        return ModelResult(name=name, response=text, duration_seconds=duration, token_count=token_count)
    except Exception as exc:
        duration = time.perf_counter() - start_time
        logger.exception("Error executing %s", name)
        return ModelResult(
            name=name,
            response="",
            duration_seconds=duration,
            error=str(exc),
        )


def build_sidebar() -> None:
    st.sidebar.title("Settings")
    st.sidebar.markdown(
        "Use the `.env` file to configure API keys and endpoints before running the app."
    )
    st.sidebar.write("### Environment variables")
    st.sidebar.code(
        "OPENAI_API_KEY, OPENAI_URL, DEEPSEEK_API_KEY, DEEPSEEK_URL, GEMMA_API_KEY, GEMMA_URL"
    )


def main() -> None:
    st.set_page_config(
        page_title="Multi LLM Response Comparison Portal",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    build_sidebar()

    st.title("Multi LLM Chat GPT IIT PATNA")
    st.markdown(
        "Compare responses from DeepSeek, OpenAI, and Google Gemma/Gemini side by side."
    )

    prompt = st.text_area("Question:", height=120, key="prompt_input")

    col_submit, col_clear = st.columns([1, 1])
    with col_submit:
        submit_clicked = st.button("Submit")
    with col_clear:
        clear_clicked = st.button("Clear")

    if clear_clicked:
        st.session_state.prompt_input = ""
        st.experimental_rerun()

    if submit_clicked and prompt:
        st.session_state.last_prompt = prompt
        with st.spinner("Generating responses from all models..."):
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                futures = {
                    executor.submit(run_model, "DeepSeek", get_deepseek_response, prompt): "DeepSeek",
                    executor.submit(run_model, "OpenAI", get_openai_response, prompt): "OpenAI",
                    executor.submit(run_model, "Google Gemma/Gemini", get_gemma_response, prompt): "Google Gemma/Gemini",
                }
                results = [future.result() for future in concurrent.futures.as_completed(futures)]

        columns = st.columns(3)
        for column, model_name in zip(columns, ["DeepSeek", "OpenAI", "Google Gemma/Gemini"]):
            result = next((r for r in results if r.name == model_name), None)
            with column:
                st.subheader(model_name)
                if result is None:
                    st.error("No result returned.")
                    continue
                if result.error:
                    st.error(f"Error: {result.error}")
                else:
                    container = st.container()
                    container.markdown(
                        f"**Response time:** {result.duration_seconds:.2f}s  \n"
                        f"**Token count:** {result.token_count if result.token_count is not None else 'N/A'}"
                    )
                    container.text_area(
                        "",
                        value=result.response,
                        height=360,
                        key=f"response_{model_name}",
                    )

    elif "last_prompt" in st.session_state and st.session_state.last_prompt:
        st.info("Enter a prompt and click Submit to compare model responses.")


if __name__ == "__main__":
    main()
