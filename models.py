from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from key_manager import key_manager
from logger import get_logger

logger = get_logger("book_agent.models")

def get_llm(tools=None):
    """Returns a Chat model with Google GenAI as primary and Groq as fallback.
    If tools are provided, they are bound to both models before establishing the fallback chain."""
    gemini_key = key_manager.get_valid_key("gemini")
    groq_key = key_manager.get_valid_key("groq")

    # Initialize primary model
    # Expects GOOGLE_API_KEY environment variable or passed explicitly
    primary_model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.2, # Low temp for factual responses
        max_retries=1,
        api_key=gemini_key
    )
    
    # Initialize fallback model
    # Expects GROQ_API_KEY environment variable or passed explicitly
    fallback_model = ChatGroq(
        model_name="llama-3.3-70b-versatile",
        temperature=0.2,
        max_retries=2,
        api_key=groq_key
    )
    
    if tools:
        primary_model = primary_model.bind_tools(tools)
        fallback_model = fallback_model.bind_tools(tools)
        
    # Langchain's robust fallback mechanism
    # If the primary model fails (rate limit, token error, auth error), it automatically hits Groq.
    robust_llm = primary_model.with_fallbacks([fallback_model])
    
    return robust_llm
