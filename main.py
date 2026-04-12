import json
from fastapi import FastAPI, HTTPException, Depends, status, BackgroundTasks
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, model_validator
from typing import Optional, Any
from agent import compile_graph, compile_recommendation_graph
from langchain_core.messages import HumanMessage
from firebase_init import get_auth, initialize_firebase

from logger import get_logger

logger = get_logger("book_agent.main")

import os

BASE_DIR = os.environ.get("BASE_DIR", "")

# Initialize Firebase once at startup
initialize_firebase()

app = FastAPI(
    title="Lightweight Book Chatbot API",
    description="A chatbot that can search books, internet, and check user books using LangGraph."
)

# Compile the LangGraph application (no memory needed for single-shot lookups)
agent_app = compile_graph()
recommendation_app = compile_recommendation_graph()

security = HTTPBearer()

def get_current_user_id(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    """Verifies the Firebase ID Token from the Authorization header and returns the user UID."""
    token = credentials.credentials
    try:
        auth = get_auth()
        if not auth:
            logger.error("Firebase not initialized! Cannot verify auth tokens.")
            raise Exception("Firebase authentication not available")
        
        # Verify the cryptographic validity of the token with Firebase
        decoded_token = auth.verify_id_token(token)
        uid = decoded_token['uid']
        print(f"\n[DEBUG] Successfully authenticated user with UID: {uid}\n")
        logger.info(f"Authenticated request for UID: {uid}")
        return uid
        
    except Exception as e:
        logger.error(f"Authentication failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired Firebase ID token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

class BookLookupRequest(BaseModel):
    isbn: str
    image_size: str = "M"  # S, M, or L
    llm_provider: str = "cerebras"  # 'cerebras' or 'openrouter'
    cerebras_key: Optional[str] = None
    openrouter_key: Optional[str] = None
    ollama_key: str
    ollama_key: str

class BookResponse(BaseModel):
    isbn: Optional[str] = None
    title: Optional[str] = None
    subtitle: Optional[str] = None
    author: Optional[str] = None
    series_title: Optional[str] = None
    series_number: Optional[str] = None
    category: Optional[str] = None
    description: Optional[str] = None
    cover_image_url: Optional[str] = None
    rating: Optional[float] = None
    rating_count: Optional[int] = None
    rating_source: Optional[str] = None
    publisher: Optional[str] = None
    publish_date: Optional[Any] = None
    number_of_pages: Optional[int] = 0
    language: Optional[str] = None
    in_my_library: bool = False

    @model_validator(mode='before')
    @classmethod
    def fix_hallucinated_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            # The LLM sometimes hallucinates a single 'series' field instead of two
            if 'series' in data and not data.get('series_title'):
                series_str = data.get('series')
                if isinstance(series_str, str):
                    if '#' in series_str:
                        parts = series_str.split('#', 1)
                        data['series_title'] = parts[0].strip()
                        data['series_number'] = parts[1].strip()
                    else:
                        data['series_title'] = series_str
            # Force empty strings to be null for consistency
            for k, v in data.items():
                if v == "":
                    data[k] = None
        return data

@app.get("/")
async def root():
    """Simple health check endpoint."""
    return {"message": "Welcome to the Lightweight Book Chatbot API"}

class LibCheckRequest(BaseModel):
    title: str
    author: str = ""

@app.post("/lib/check")
async def lib_check(req: LibCheckRequest, user_id: str = Depends(get_current_user_id)):
    """
    Check if a book is in the user's library using title and author.
    """
    try:
        from firebase_init import get_firestore_client
        db = get_firestore_client()
        if not db:
            raise HTTPException(status_code=500, detail="Firebase not configured.")
            
        # We can do a basic physical search over all the user's books 
        # (similar to the search_user_books_local tool logic)
        query = db.collection('users').document(user_id).collection('books')
        docs = query.stream()
        
        search_terms = []
        if req.title:
            search_terms.extend([t.lower().strip() for t in req.title.split() if t.strip()])
        if req.author:
            search_terms.extend([t.lower().strip() for t in req.author.split() if t.strip()])
            
        if not search_terms:
            return {"in_my_library": False, "message": "No search terms provided"}
            
        book_matches = []
        for doc in docs:
            book_data = doc.to_dict()
            searchable_text = " ".join([
                str(book_data.get('title', '')),
                str(book_data.get('author', '')),
                str(book_data.get('series', ''))
            ]).lower()
            
            # Require at least one term match
            if any(term in searchable_text for term in search_terms):
                book_matches.append(book_data.get('title', doc.id))
                
        is_owned = len(book_matches) > 0
        return {
            "in_my_library": is_owned,
            "matched_titles": book_matches
        }
        
    except Exception as e:
        logger.error(f"Error checking library for user {user_id}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to query library")

@app.post("/book/lookup")
async def book_lookup(req: BookLookupRequest, user_id: str = Depends(get_current_user_id)):
    """
    Look up book information by ISBN using the LangGraph Agent.
    Returns structured book data as JSON including if it is in the user's library.
    """
    # Validate ISBN format
    isbn_clean = req.isbn.strip().replace("-", "")
    if not isbn_clean.isdigit() or len(isbn_clean) not in [10, 13]:
        logger.warning(f"Invalid ISBN format provided: {req.isbn}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid ISBN format. ISBN must be 10 or 13 digits."
        )
    
    # Validate image size
    if req.image_size.upper() not in ["S", "M", "L"]:
        logger.warning(f"Invalid image size provided: {req.image_size}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image size. Must be 'S', 'M', or 'L'."
        )
    # Validate LLM provider
    llm_provider = req.llm_provider.lower()
    if llm_provider not in ["cerebras", "openrouter"]:
        logger.warning(f"Invalid LLM provider: {req.llm_provider}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid llm_provider. Must be 'cerebras' or 'openrouter'."
        )
    
    # Determine which API key to use based on provider
    if llm_provider == "openrouter":
        api_key = req.openrouter_key
        if not api_key:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="openrouter_key is required when llm_provider is 'openrouter'"
            )
    else:  # cerebras
        api_key = req.cerebras_key
        if not api_key:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="cerebras_key is required when llm_provider is 'cerebras'"
            )
        
    config = {
        "configurable": {
            "user_id": user_id,
            "llm_provider": llm_provider,
            "cerebras_key": api_key if llm_provider == "cerebras" else None,
            "openrouter_key": api_key if llm_provider == "openrouter" else None,
            "ollama_key": req.ollama_key
        }
    }
    
    # Send a single HumanMessage to the agent asking it to research the ISBN
    state = {
        "messages": [
            HumanMessage(content=f"Research the book with ISBN {isbn_clean} and return its details as JSON. Check my library to see if I already own it. Please try to fetch the {req.image_size.upper()} sized cover image representation if you get cover image logic.")
        ]
    }
    
    try:
        # Run the agent graph
        result = agent_app.invoke(state, config=config)
        
        # Extract the final AI message which should just be the JSON
        final_message = result["messages"][-1]
        
        content = final_message.content
        if isinstance(content, list):
            content = "\\n".join(block.get("text", "") for block in content if isinstance(block, dict) and "text" in block)
        elif not isinstance(content, str):
            content = str(content)
            
        # Optional: Attempt to parse JSON directly to ensure it succeeded
        try:
            # The LLM might wrap in ```json ... ```
            import re
            clean_content = re.sub(r"^```(?:json)?\s*", "", content.strip())
            clean_content = re.sub(r"\s*```$", "", clean_content)
            parsed_json = json.loads(clean_content)
            
            # Use Pydantic to ensure all keys exist and types match
            book_response = BookResponse(**parsed_json)
            
            logger.info(f"Successfully returned book data for ISBN {req.isbn} to user {user_id}")
            return book_response.model_dump()
            
        except ValueError as ve:
            logger.warning(f"Failed to validate JSON semantics: {str(ve)}")
            return {
                "error": True, 
                "message": "We found some information about this book, but the Artificial Intelligence formatted it strangely. Please try your search again.", 
                "technical_details": str(ve)
            }
        except json.JSONDecodeError as de:
            logger.warning(f"Failed to decode JSON from agent: {content}")
            return {
                "error": True, 
                "message": "We had trouble reading the information provided by our book finding engine. Please try searching for this book again.", 
                "technical_details": "Invalid JSON mapping"
            }
            
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Error processing lookup for ISBN {req.isbn}: {error_msg}", exc_info=True)
        
        if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg.upper() or "quota" in error_msg.lower() or "rate limit" in error_msg.lower():
            raise HTTPException(status_code=429, detail={
                "error": True, 
                "message": "Our book finding engine is currently quite busy! Please wait a moment and then try your search again."
            })
        else:
            raise HTTPException(status_code=500, detail={
                "error": True, 
                "message": "Something went wrong while trying to search for your book. We are looking into it. Please try again later."
            })

class RecommendationRequest(BaseModel):
    llm_provider: str = "cerebras"  # 'cerebras' or 'openrouter'
    cerebras_key: Optional[str] = None
    openrouter_key: Optional[str] = None
    ollama_key: str

@app.post("/book/recommendations")
async def book_recommendations(req: RecommendationRequest, user_id: str = Depends(get_current_user_id)):
    """
    Look up book recommendations for the user based on their library.
    Returns markdown formatted text.
    """
    # Validate LLM provider
    llm_provider = req.llm_provider.lower()
    if llm_provider not in ["cerebras", "openrouter"]:
        logger.warning(f"Invalid LLM provider: {req.llm_provider}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid llm_provider. Must be 'cerebras' or 'openrouter'."
        )
    
    # Determine which API key to use based on provider
    if llm_provider == "openrouter":
        api_key = req.openrouter_key
        if not api_key:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="openrouter_key is required when llm_provider is 'openrouter'"
            )
    else:  # cerebras
        api_key = req.cerebras_key
        if not api_key:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="cerebras_key is required when llm_provider is 'cerebras'"
            )
    
    config = {
        "configurable": {
            "user_id": user_id,
            "llm_provider": llm_provider,
            "cerebras_key": api_key if llm_provider == "cerebras" else None,
            "openrouter_key": api_key if llm_provider == "openrouter" else None,
            "ollama_key": req.ollama_key
        }
    }
    
    state = {
        "messages": [
            HumanMessage(content="Please look at my library and provide book recommendations. Focus first on books missing from series I already own, and then recommend books based on my genres and ratings (use the books I own if no ratings exist). Return the recommendations in Markdown format.")
        ]
    }
    
    try:
        result = recommendation_app.invoke(state, config=config)
        final_message = result["messages"][-1]
        
        content = final_message.content
        if isinstance(content, list):
            content = "\\n".join(block.get("text", "") for block in content if isinstance(block, dict) and "text" in block)
        elif not isinstance(content, str):
            content = str(content)
            
        logger.info(f"Successfully generated recommendations for user {user_id}")
        return {"recommendations_markdown": content}
            
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Error generating recommendations for user {user_id}: {error_msg}", exc_info=True)
        
        if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg.upper() or "quota" in error_msg.lower() or "rate limit" in error_msg.lower():
            raise HTTPException(status_code=429, detail={
                "error": True, 
                "message": "Our recommendation engine is currently quite busy! Please wait a moment and then try again."
            })
        else:
            raise HTTPException(status_code=500, detail={
                "error": True, 
                "message": "Something went wrong while trying to generate recommendations. Please try again later."
            })

if __name__ == "__main__":
    import uvicorn
    # Lightweight server running on 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)
