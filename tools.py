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
def get_user_books_from_firebase(config: RunnableConfig, category: str = None, series: str = None) -> str:
    """Useful to find out what books the current user has in their library. 
    You DO NOT need to provide a user_id. It is automatically injected.
    You can optionally pass category or series to filter the user's books if requested."""
    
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
        
        if category:
            query = query.where(filter=FieldFilter('category', '==', category))
        if series:
            query = query.where(filter=FieldFilter('series', '==', series))
            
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
            return f"User {user_id} not found or has no books matching the criteria."
            
        return f"User {user_id} has the following books: {', '.join(books_list)}"
        
    except Exception as e:
        logger.error(f"Error querying Firebase: {str(e)}", exc_info=True)
        return f"Error querying Firebase: {str(e)}"
