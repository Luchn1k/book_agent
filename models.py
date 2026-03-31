import os
import time
from langchain_cerebras import ChatCerebras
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

def get_llm(tools=None, api_key_override: str = None):
    """Returns a Chat model exclusively using Cerebras via the provided API key.
    If tools are provided, they are bound to the model."""
    
    api_key = api_key_override
    if not api_key:
        logger.error("No CEREBRAS_API_KEY provided in request payload.")
        raise ValueError("No CEREBRAS_API_KEY provided in request payload.")

    # Get model name from environment variable
    model_name = os.environ.get("CEREBRAS_MODEL")
    if not model_name:
        logger.error("CEREBRAS_MODEL environment variable not set.")
        raise EnvironmentError("CEREBRAS_MODEL environment variable is required. Please set it in your .env file.")

    max_retries = get_max_retries()
    
    logger.info(f"Initializing Cerebras model: {model_name}")
    model = ChatCerebras(
        model=model_name,
        temperature=0.1,  # Lower temp for more deterministic, faster responses
        max_retries=max_retries,
        api_key=api_key
    )
    
    if tools:
        model = model.bind_tools(tools)
        
    return model
