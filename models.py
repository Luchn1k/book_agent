from langchain_groq import ChatGroq
from key_manager import key_manager
from logger import get_logger

logger = get_logger("book_agent.models")

def get_llm(tools=None):
    """Returns a Chat model exclusively using Groq.
    If multiple Groq keys are provided in the configuration, they are chained 
    as fallbacks to each other to bypass rate-limits.
    If tools are provided, they are bound to every model in the chain."""
    
    # We will grab all available groq keys by direct inspection of the key manager's state
    # or by repeatedly requesting valid keys until exhausted (for a single request scope).
    groq_keys_data = key_manager._keys_data.get("groq", {})
    active_keys = [k for k, v in groq_keys_data.items() if v.get("active", True)]
    
    if not active_keys:
        logger.error("No active Groq keys found! LLM initialization failed.")
        raise ValueError("No active Groq keys available.")

    models = []
    
    # Build a list of model instances, one for each active key
    for key in active_keys:
        model = ChatGroq(
            model_name="llama-3.3-70b-versatile",
            temperature=0.2, # Low temp for factual responses
            max_retries=1,   # Keep low so it falls back quickly to the next key
            api_key=key
        )
        if tools:
            model = model.bind_tools(tools)
        models.append(model)
        
    # Set the first model as the primary
    robust_llm = models[0]
    
    # If there are multiple keys, chain the rest as fallbacks
    # so if one hits a rate limit, it seamlessly uses the next key.
    if len(models) > 1:
        robust_llm = robust_llm.with_fallbacks(models[1:])
        
    return robust_llm
