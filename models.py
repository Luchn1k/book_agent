import os
from langchain_cerebras import ChatCerebras
from logger import get_logger

logger = get_logger("book_agent.models")

def get_llm(tools=None, api_key_override: str = None):
    """Returns a Chat model exclusively using Cerebras via the provided API key.
    If tools are provided, they are bound to the model."""
    
    api_key = api_key_override
    if not api_key:
        logger.error("No CEREBRAS_API_KEY provided in request payload.")
        raise ValueError("No CEREBRAS_API_KEY provided in request payload.")

    model = ChatCerebras(
        model="gpt-oss-120b", # Cerebras hosts Llama 3.1 8B and 70B
        temperature=0.2, # Low temp for factual responses
        max_retries=1,
        api_key=api_key
    )
    
    if tools:
        model = model.bind_tools(tools)
        
    return model
