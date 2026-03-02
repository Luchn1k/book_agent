from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from key_manager import key_manager
from logger import get_logger

logger = get_logger("book_agent.models")

def get_llm(tools=None):
    """Returns a Chat model with Google GenAI as primary and Groq as fallback.
    If tools are provided, they are bound to both models before establishing the custom fallback wrapper."""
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
        
    class FallbackLLM:
        def __init__(self, primary, fallback):
            self.primary = primary
            self.fallback = fallback

        def invoke(self, messages, *args, **kwargs):
            try:
                return self.primary.invoke(messages, *args, **kwargs)
            except Exception as e:
                logger.warning(f"Primary model failed with error: {str(e)}. Attempting explicit Groq fallback...")
                return self.fallback.invoke(messages, *args, **kwargs)

    robust_llm = FallbackLLM(primary_model, fallback_model)
    return robust_llm
