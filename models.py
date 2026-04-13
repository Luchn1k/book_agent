import os
import time
from langchain_google_genai import ChatGoogleGenerativeAI
from logger import get_logger

logger = get_logger("book_agent.models")

def get_max_retries():
    """Get max retries from environment variable, default to 5"""
    try:
        return int(os.environ.get("MAX_RETRIES", "5"))
    except ValueError:
        return 5

def exponential_backoff_retry(func, max_retries=None, *args, **kwargs):
    """
    Retry a function with exponential backoff.
    Delays: 2s, 6s, 18s, 54s, 162s (3^n * 2 pattern)
    """
    if max_retries is None:
        max_retries = get_max_retries()
    
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            error_str = str(e)
            # Check if it's a rate limit or queue error
            is_rate_limit = any(x in error_str.lower() for x in ['429', 'rate limit', 'too many requests', 'queue_exceeded', 'resource_exhausted'])
            
            if is_rate_limit and attempt < max_retries - 1:
                delay = (3 ** attempt) * 2  # 2, 6, 18, 54, 162...
                logger.warning(f"Rate limit hit (attempt {attempt + 1}/{max_retries}). Retrying in {delay}s... Error: {error_str}")
                time.sleep(delay)
            else:
                # Not a rate limit error or last attempt, raise it
                raise

def get_llm(tools=None):
    """Returns a ChatGoogleGenerativeAI model using Gemini API key from environment.
    If tools are provided, they are bound to the model."""
    
    # Get API key from environment
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        logger.error("GEMINI_API_KEY environment variable not set.")
        raise EnvironmentError("GEMINI_API_KEY environment variable is required. Please set it in your .env file.")

    # Get model name from environment variable
    model_name = os.environ.get("GEMINI_MODEL", "gemma-2-27b-it")
    
    max_retries = get_max_retries()
    
    # Gemma 2 27B supports 8192 token context window
    # For output: use 8192 for recommendations (needs more space), 4096 for lookups
    max_output = int(os.environ.get("MAX_OUTPUT_TOKENS", "8192"))
    
    logger.info(f"Initializing Google Gemini model: {model_name} (max_output_tokens={max_output})")
    model = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0.1,
        max_retries=max_retries,
        google_api_key=api_key,
        max_output_tokens=max_output,
         # Add timeout to prevent hanging requests
    )
    
    if tools:
        # Gemini supports parallel function calling natively - no explicit flag needed
        # The model automatically executes independent tools in parallel
        model = model.bind_tools(tools)
        
    return model
