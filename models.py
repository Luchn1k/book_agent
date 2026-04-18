import os
from google.adk.models import Gemini
from dotenv import load_dotenv
from logger import get_logger

load_dotenv()
logger = get_logger("book_agent.models")


def get_max_retries() -> int:
    try:
        return int(os.environ.get("MAX_RETRIES", "5"))
    except ValueError:
        return 5


def get_thinking_budget() -> int:
    """Configurable Gemma 4 reasoning budget (env: GEMMA_THINKING_BUDGET, default 4096)."""
    try:
        return int(os.environ.get("GEMMA_THINKING_BUDGET", "4096"))
    except ValueError:
        return 4096


def get_model() -> Gemini:
    """Returns a Gemma 4 ADK Gemini wrapper using the correct model ID format."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        logger.error("GEMINI_API_KEY / GOOGLE_API_KEY not set.")
        raise EnvironmentError("GEMINI_API_KEY is required.")

    # Correct model ID for Gemini API (no 'google/' prefix)
    model_name = os.environ.get("GEMMA_MODEL", "gemma-4-31b-it")
    logger.info(f"Initializing model: {model_name}")

    # ADK Gemini only accepts: model, speech_config, retry_options
    # Temperature and thinking_budget go on the planner (BuiltInPlanner + ThinkingConfig)
    return Gemini(model=model_name)
