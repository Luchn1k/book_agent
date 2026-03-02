import json
import urllib.request
import os
import firebase_admin
from firebase_admin import credentials, firestore
from typing import List, Dict, Any
from langchain_core.tools import tool

from key_manager import key_manager
from logger import get_logger

logger = get_logger("book_agent.tools")

try:
    from ollama import Client as OllamaClient
except ImportError:
    OllamaClient = None


@tool
def ollama_web_search(query: str) -> str:
    """Useful to search the internet for book reviews, current events, or general information using Ollama Search."""
    logger.info(f"Tool Call: ollama_web_search(query='{query}')")
    api_key = key_manager.get_valid_key("ollama")
    if not api_key:
        logger.error("Failed to get valid key for Ollama")
        return "Error: No valid Ollama API keys available or rate limit reached."
    
    try:
        url = "https://ollama.com/api/web_search"
        data = json.dumps({"query": query}).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Authorization", f"Bearer {api_key}")
        req.add_header("Content-Type", "application/json")
        req.add_header("User-Agent", "BookAgent/1.0 (contact@example.com)")
        
        with urllib.request.urlopen(req) as response:
            response_data = json.loads(response.read().decode())
            
        results = response_data.get("results", [])
        if not results:
            logger.warning("Ollama web search returned 0 items.")
            return "No internet results found for the query."
            
        summary = []
        for item in results:
            title = item.get("title", "")
            content = item.get("content", "")
            summary.append(f"Title: {title}\\nContent: {content}\\n---")
            
        return "\\n".join(summary)
            
    except Exception as e:
        logger.error(f"Error executing Ollama web search: {str(e)}", exc_info=True)
        # Mark key as failed if it's an unauthorized error
        if "401" in str(e) or "403" in str(e) or "Authorization" in str(e):
            logger.warning(f"Marking Ollama key as failed due to auth error: {e}")
            key_manager.mark_key_failed("ollama", api_key)
        return f"Error executing Ollama web search: {str(e)}"

@tool
def open_library_search(query: str, max_results: int = 3) -> str:
    """Useful to search for books by title, author, or keyword using the Open Library API."""
    logger.info(f"Tool Call: open_library_search(query='{query}', max_results={max_results})")
    url = f"https://openlibrary.org/search.json?q={urllib.parse.quote(query)}&limit={max_results}"
    try:
        req = urllib.request.Request(url)
        req.add_header('User-Agent', 'BookAgent/1.0 (contact@example.com)')
        
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode())
            
        items = data.get("docs", [])
        if not items:
            logger.warning("Open Library query returned 0 items.")
            return "No books found for the query."
            
        results = []
        for item in items:
            title = item.get("title", "Unknown Title")
            authors = ", ".join(item.get("author_name", ["Unknown Author"]))
            publish_year = item.get("first_publish_year", "Unknown Year")
            results.append(f"Title: {title}, Authors: {authors}, First Published: {publish_year}")
            
        return "\\n\\n".join(results)
    except Exception as e:
        logger.error(f"Error querying Open Library API: {str(e)}", exc_info=True)
        return f"Error querying Open Library API: {str(e)}"

# --- Firebase Integration ---
BASE_DIR = os.environ.get("BASE_DIR", "")
default_creds_path = os.path.join(BASE_DIR, "google-services.json") if BASE_DIR else "google-services.json"
FIREBASE_CREDENTIALS_PATH = os.environ.get("FIREBASE_CREDENTIALS_PATH", default_creds_path)

def _get_firestore_client():
    if not firebase_admin._apps:
        if os.path.exists(FIREBASE_CREDENTIALS_PATH):
            cred = credentials.Certificate(FIREBASE_CREDENTIALS_PATH)
            firebase_admin.initialize_app(cred)
        else:
            logger.warning(f"Firebase credentials not found at {FIREBASE_CREDENTIALS_PATH}. Firebase tool will fail.")
            return None
    return firestore.client()

from langchain_core.runnables import RunnableConfig

@tool
def get_user_books_from_firebase(config: RunnableConfig) -> str:
    """Useful to find out the names of ALL books the current user has in their library. 
    This tool ONLY returns a list of book titles. 
    Use this to get an overview of what books they own before searching for details.
    You DO NOT need to provide a user_id. It is automatically injected."""
    
    logger.info(f"Tool Call: get_user_books_from_firebase()")
    user_id = config.get("configurable", {}).get("user_id")
    if not user_id:
        return "Error: user_id is missing from the conversational context."
        
    db = _get_firestore_client()
    if not db:
        return "Error: Firebase is not configured. Please supply the firebase_credentials.json file in the root directory."
        
    try:
        from google.cloud.firestore_v1.base_query import FieldFilter
        
        # Based on the user's database structure: users/{user_id}/books
        query = db.collection('users').document(user_id).collection('books')
            
        docs = query.stream()
        
        books_list = []
        for doc in docs:
            book_data = doc.to_dict()
            # Try to grab the title, fallback to the document ID
            title = book_data.get('title', doc.id)
            books_list.append(title)
            
        if not books_list:
            # Assumption 2 Fallback: Check if there's a user document that contains an array of book IDs or titles.
            user_doc = db.collection('users').document(user_id).get()
            if user_doc.exists:
                user_data = user_doc.to_dict()
                if 'books' in user_data and isinstance(user_data['books'], list):
                    books_list = [str(b) for b in user_data['books']]
                    
        if not books_list:
            return f"User {user_id} not found or has no books."
            
        print(f"User {user_id} has the following books: {', '.join(books_list)}")
        return f"User {user_id} has the following books: {', '.join(books_list)}"
        
    except Exception as e:
        logger.error(f"Error querying Firebase: {str(e)}", exc_info=True)
        return f"Error querying Firebase: {str(e)}"

@tool
def get_user_book_details_from_firebase(config: RunnableConfig, limit: int = 10, offset: int = 0) -> str:
    """Useful to get detailed information about the user's books (e.g., author, isbn, publisher), EXCLUDING descriptions and image URLs.
    Use this when you need ALL details mapped to the user without any search keywords.
    Supports pagination via `limit` (default 10) and `offset` (default 0).
    You DO NOT need to provide a user_id. It is automatically injected."""
    
    logger.info(f"Tool Call: get_user_book_details_from_firebase(limit={limit}, offset={offset})")
    user_id = config.get("configurable", {}).get("user_id")
    if not user_id:
        return "Error: user_id is missing from the conversational context."
        
    db = _get_firestore_client()
    if not db:
        return "Error: Firebase is not configured. Please supply the firebase_credentials.json file in the root directory."
        
    try:
        from google.cloud.firestore_v1.base_query import FieldFilter
        query = db.collection('users').document(user_id).collection('books')
        
        docs = query.stream()
        
        books_list = []
        for doc in docs:
            book_data = doc.to_dict()

            # Exclude description and imageUrl to save tokens
            book_data.pop('description', None)
            book_data.pop('imageUrl', None)
            
            # Keep document ID just in case
            if 'id' not in book_data:
                book_data['id'] = doc.id
                
            books_list.append(book_data)
            
        # Paginate results
        total_books = len(books_list)
        paginated_books = books_list[offset:offset+limit]
        
        if not paginated_books:
            return f"No book details found matching criteria (Total matched: {total_books}, Offset: {offset})."
            
        import json
        return json.dumps({
            "total_matches": total_books,
            "returned_count": len(paginated_books),
            "offset": offset,
            "limit": limit,
            "books": paginated_books
        }, indent=2)
        
    except Exception as e:
        logger.error(f"Error querying Firebase for details: {str(e)}", exc_info=True)
        return f"Error querying Firebase details: {str(e)}"

@tool
def search_user_books_local(config: RunnableConfig, keywords: str, limit: int = 50, offset: int = 0) -> str:
    """Useful to physically search a user's library using one or more keywords.
    This splits the keywords string on spaces in python, and checks if ANY of those keywords
    exist (case-insensitive) in the book's title, author, category, or series fields.
    Returns detailed book records (excluding description and imageUrl format) matching the criteria.
    Supports pagination via `limit` (default 50) and `offset` (default 0).
    You DO NOT need to provide a user_id. It is automatically injected."""
    
    logger.info(f"Tool Call: search_user_books_local(keywords='{keywords}', limit={limit}, offset={offset})")
    user_id = config.get("configurable", {}).get("user_id")
    if not user_id:
        return "Error: user_id is missing from the conversational context."
        
    db = _get_firestore_client()
    if not db:
        return "Error: Firebase is not configured. Please supply the firebase_credentials.json file in the root directory."
        
    try:
        from google.cloud.firestore_v1.base_query import FieldFilter
        query = db.collection('users').document(user_id).collection('books')
        
        docs = query.stream()
        
        # Split keywords
        search_terms = [term.lower().strip() for term in keywords.split() if term.strip()]
        
        books_list = []
        for doc in docs:
            book_data = doc.to_dict()
            
            # Compute a single string containing all searchable fields
            searchable_text = " ".join([
                str(book_data.get('title', '')),
                str(book_data.get('author', '')),
                str(book_data.get('category', '')),
                str(book_data.get('series', '')),
            ]).lower()
            
            # Check if any search term is part of any of text
            matches = any(term in searchable_text for term in search_terms)
            
            if matches:
                # Exclude description and imageUrl to save tokens
                book_data.pop('description', None)
                book_data.pop('imageUrl', None)
                
                # Keep document ID just in case
                if 'id' not in book_data:
                    book_data['id'] = doc.id
                    
                books_list.append(book_data)
                
        # Paginate results
        total_books = len(books_list)
        paginated_books = books_list[offset:offset+limit]
        
        if not paginated_books:
            return f"No books found matching criteria '{keywords}' (Total matched: {total_books}, Offset: {offset})."
            
        import json
        return json.dumps({
            "total_matches": total_books,
            "returned_count": len(paginated_books),
            "offset": offset,
            "limit": limit,
            "books": paginated_books
        }, indent=2)
        
    except Exception as e:
        logger.error(f"Error querying Firebase local search: {str(e)}", exc_info=True)
        return f"Error querying local search: {str(e)}"
