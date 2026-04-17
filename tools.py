import json
import urllib.request
import urllib.parse
import os
import time
from typing import List, Dict, Any
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from firebase_init import get_firestore_client
from ddgs import DDGS

from logger import get_logger

logger = get_logger("book_agent.tools")

def get_max_retries():
    """Get max retries from environment variable, default to 5"""
    try:
        return int(os.environ.get("MAX_RETRIES", "5"))
    except ValueError:
        return 5

def exponential_backoff_retry(func, *args, **kwargs):
    """
    Retry a function with exponential backoff.
    Delays: 2s, 6s, 18s, 54s, 162s (3^n * 2 pattern)
    """
    max_retries = get_max_retries()
    
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            error_str = str(e)
            # Check if it's a rate limit or network error
            is_retryable = any(x in error_str.lower() for x in ['429', 'rate limit', 'too many requests', 'queue_exceeded', 'resource_exhausted', 'timeout', 'connection'])
            
            if is_retryable and attempt < max_retries - 1:
                delay = (3 ** attempt) * 2  # 2, 6, 18, 54, 162...
                logger.warning(f"Retryable error (attempt {attempt + 1}/{max_retries}). Retrying in {delay}s... Error: {error_str}")
                time.sleep(delay)
            else:
                # Not a retryable error or last attempt, raise it
                raise

@tool
def duckduckgo_search(query: str, config: RunnableConfig) -> str:
    """Search internet for book information using DuckDuckGo. Use ONCE with comprehensive query asking for ALL missing fields together (e.g., 'book title author series number description pages publisher date')."""
    start_time = time.time()
    logger.info(f"Tool Call: duckduckgo_search(query='{query}')")
    
    try:
        # Use the ddgs library for reliable results
        with DDGS() as ddgs:
            # Get top 5 text search results
            # The search results in v9+ are returned directly as a list or generator
            results = list(ddgs.text(query, max_results=5))
        
        if not results:
            logger.warning("DuckDuckGo (ddgs) search returned no results.")
            return "No internet results found. Set missing fields to null and return JSON."
        
        # Format results for the agent
        formatted_results = []
        for i, result in enumerate(results, 1):
            title = result.get('title', '')
            body = result.get('body', '')
            href = result.get('href', '')
            
            formatted_results.append(f"Result {i}:\nTitle: {title}\nContent: {body}\nSource: {href}\n")
        
        result_text = "\n".join(formatted_results)
        result_text += "\n\nExtract ALL available book data from above results. This is your only web search - get as much data as possible."
        
        elapsed = time.time() - start_time
        logger.info(f"duckduckgo_search completed in {elapsed:.2f}s")
        return result_text
        
    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"Error executing DuckDuckGo search after {elapsed:.2f}s: {str(e)}", exc_info=True)
        return f"Web search failed. Set missing fields to null and return JSON. Error: {str(e)}"


@tool
def ollama_web_search(query: str, config: RunnableConfig) -> str:
    """[DEPRECATED] Use duckduckgo_search instead. This tool is kept for backward compatibility but should not be used."""
    logger.warning("ollama_web_search is DEPRECATED. Use duckduckgo_search instead.")
    logger.info(f"Tool Call: ollama_web_search(query='{query}') [DEPRECATED]")
    
    # Get API key from environment
    api_key = os.environ.get("OLLAMA_API_KEY")
    
    if not api_key:
        logger.error("OLLAMA_API_KEY not found in environment")
        return "Error: OLLAMA_API_KEY environment variable not set."
    
    def _make_request():
        url = "https://ollama.com/api/web_search"
        data = json.dumps({"query": query}).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Authorization", f"Bearer {api_key}")
        req.add_header("Content-Type", "application/json")
        req.add_header("User-Agent", "BookAgent/1.0 (contact@example.com)")
        
        # Reduced timeout from 30s to 15s to fail faster
        with urllib.request.urlopen(req, timeout=15) as response:
            response_data = json.loads(response.read().decode())
        return response_data
    
    try:
        response_data = exponential_backoff_retry(_make_request)
            
        results = response_data.get("results", [])
        if not results:
            logger.warning("Ollama web search returned 0 items.")
            return "No internet results found. Set missing fields to null and return JSON."
            
        # Return top 5 results for comprehensive data extraction (increased from 3)
        summary = []
        for item in results[:5]:
            title = item.get("title", "")
            content = item.get("content", "")
            # Increased content limit to 300 chars for better data extraction
            if len(content) > 300:
                content = content[:300] + "..."
            summary.append(f"Title: {title}\nContent: {content}\n---")
        
        result_text = "\n".join(summary)
        result_text += "\n\nExtract ALL available book data from above results. This is your only web search - get as much data as possible."
        return result_text
            
    except Exception as e:
        logger.error(f"Error executing Ollama web search: {str(e)}", exc_info=True)
        return f"Web search failed. Set missing fields to null and return JSON. Error: {str(e)}"


@tool
def search_book_cover_image(title: str, author: str) -> str:
    """Find book cover image URL when Open Library doesn't have one. Searches Google Books API."""
    logger.info(f"Tool Call: search_book_cover_image(title='{title}', author='{author}')")
    
    try:
        # Search Google Books API
        query = f"{title} {author}".replace(" ", "+")
        url = f"https://www.googleapis.com/books/v1/volumes?q={query}&maxResults=1"
        
        req = urllib.request.Request(url)
        req.add_header('User-Agent', 'BookAgent/1.0 (contact@example.com)')
        
        # Reduced timeout from 10s to 5s
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode())
        
        if data.get("totalItems", 0) > 0:
            items = data.get("items", [])
            if items:
                volume_info = items[0].get("volumeInfo", {})
                image_links = volume_info.get("imageLinks", {})
                
                # Try to get the largest available image
                cover_url = (
                    image_links.get("extraLarge") or
                    image_links.get("large") or
                    image_links.get("medium") or
                    image_links.get("small") or
                    image_links.get("thumbnail")
                )
                
                if cover_url:
                    # Convert to HTTPS and fix zoom parameter for better quality
                    cover_url = cover_url.replace("http://", "https://")
                    # Remove zoom=1 parameter which makes images darker
                    cover_url = cover_url.replace("&zoom=1", "")
                    logger.info(f"Found cover image: {cover_url}")
                    return f"Cover image URL: {cover_url}"
        
        logger.warning(f"No cover image found for '{title}' by {author}")
        return "No cover image found."
        
    except Exception as e:
        logger.error(f"Error searching for cover image: {str(e)}", exc_info=True)
        return f"Error searching for cover image: {str(e)}"


@tool
def open_library_isbn_search(isbn: str) -> str:
    """Fetch book details by ISBN from Open Library API. Returns comprehensive book metadata."""
    logger.info(f"Tool Call: open_library_isbn_search(isbn='{isbn}')")
    url = f"https://openlibrary.org/api/books?bibkeys=ISBN:{urllib.parse.quote(isbn)}&format=json&jscmd=data"
    
    def _make_request():
        req = urllib.request.Request(url)
        req.add_header('User-Agent', 'BookAgent/1.0 (contact@example.com)')
        
        # Reduced timeout from 30s to 10s
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode())
        return data
    
    try:
        data = exponential_backoff_retry(_make_request)
        key = f"ISBN:{isbn}"
        if key not in data:
            logger.warning(f"ISBN {isbn} not found in Open Library.")
            return f"No book found for ISBN: {isbn}"
            
        book_info = data[key]
        
        # Enhance cover image URLs with all available sizes
        cover = book_info.get("cover", {})
        if cover:
            # Check if Open Library actually has cover images (not just empty object)
            # Open Library provides small, medium, large URLs in the cover object
            small_url = cover.get("small")
            medium_url = cover.get("medium")
            large_url = cover.get("large")
            
            # Only use Open Library URLs if they actually exist
            # Otherwise, leave as null so agent can try Google Books
            book_info["cover_image_small"] = small_url if small_url else None
            book_info["cover_image_medium"] = medium_url if medium_url else None
            book_info["cover_image_large"] = large_url if large_url else None
        else:
            # No cover object at all - set all to None
            book_info["cover_image_small"] = None
            book_info["cover_image_medium"] = None
            book_info["cover_image_large"] = None
        
        # Ensure subtitle is explicitly included
        if "subtitle" not in book_info:
            book_info["subtitle"] = None
            
        # Extract and format authors
        authors = book_info.get("authors", [])
        if authors:
            book_info["author_names"] = ", ".join(a.get("name", "") for a in authors)
        
        # Extract subjects/genres - limit to top 5 to reduce tokens
        subjects = book_info.get("subjects", [])
        if subjects:
            book_info["subject_list"] = [s.get("name", s) if isinstance(s, dict) else s for s in subjects[:5]]
        
        # Extract description from notes or excerpts
        description = None
        if isinstance(book_info.get("notes"), dict):
            description = book_info["notes"].get("value", None)
        elif isinstance(book_info.get("notes"), str):
            description = book_info["notes"]
        elif book_info.get("excerpts"):
            excerpts = book_info["excerpts"]
            if excerpts and len(excerpts) > 0:
                description = excerpts[0].get("text", None)
        
        if description:
            book_info["description_text"] = description
        
        return json.dumps(book_info, indent=2)
    except Exception as e:
        logger.error(f"Error querying Open Library API: {str(e)}", exc_info=True)
        return f"Error querying Open Library API: {str(e)}"

# --- Firebase Integration ---

def _clean_book_data(doc) -> Dict[str, Any]:
    """Helper function to convert a Firestore document to a dictionary 
    while dropping heavy text fields to save token space."""
    book_data = doc.to_dict()
    # Exclude description and imageUrl to save tokens (Strategy 5: Be selective with Context)
    book_data.pop('description', None)
    book_data.pop('imageUrl', None)
    # Remove other heavy/unnecessary fields
    book_data.pop('notes', None)
    book_data.pop('excerpts', None)
    # Ensure document ID is kept if 'id' wasn't natively set
    if 'id' not in book_data:
        book_data['id'] = doc.id
    return book_data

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
        
    db = get_firestore_client()
    if not db:
        return "Error: Firebase is not configured. Please supply the firebase_credentials.json file in the root directory."
        
    try:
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
        
    db = get_firestore_client()
    if not db:
        return "Error: Firebase is not configured. Please supply the firebase_credentials.json file in the root directory."
        
    try:
        query = db.collection('users').document(user_id).collection('books')
        docs = query.stream()
        
        books_list = [_clean_book_data(doc) for doc in docs]
            
        # Paginate results
        total_books = len(books_list)
        paginated_books = books_list[offset:offset+limit]
        
        if not paginated_books:
            return f"No book details found matching criteria (Total matched: {total_books}, Offset: {offset})."
            
        return json.dumps({
            "total_matches": total_books,
            "returned_count": len(paginated_books),
            "offset": offset,
            "limit": limit,
            "books": paginated_books
        })
        
    except Exception as e:
        logger.error(f"Error querying Firebase for details: {str(e)}", exc_info=True)
        return f"Error querying Firebase details: {str(e)}"

@tool
def check_book_in_library_by_title(config: RunnableConfig, title: str, author: str = "") -> str:
    """Check if a book exists in user's library by matching title and optionally author.
    This is more reliable than ISBN matching since the same book can have multiple ISBNs (different editions).
    Returns 'true' if found, 'false' if not found, with matching book details if found.
    You DO NOT need to provide a user_id. It is automatically injected."""
    
    logger.info(f"Tool Call: check_book_in_library_by_title(title='{title}', author='{author}')")
    user_id = config.get("configurable", {}).get("user_id")
    if not user_id:
        return "Error: user_id is missing from the conversational context."
        
    db = get_firestore_client()
    if not db:
        return "Error: Firebase is not configured. Please supply the firebase_credentials.json file in the root directory."
        
    try:
        query = db.collection('users').document(user_id).collection('books')
        docs = query.stream()
        
        # Normalize search terms for fuzzy matching
        title_lower = title.lower().strip()
        author_lower = author.lower().strip() if author else ""
        
        for doc in docs:
            book_data = doc.to_dict()
            book_title = str(book_data.get('title', '')).lower().strip()
            book_author = str(book_data.get('author', '')).lower().strip()
            
            # Check if title matches (fuzzy: check if one contains the other)
            title_match = title_lower in book_title or book_title in title_lower
            
            # If author provided, check author match too
            author_match = True
            if author_lower:
                author_match = author_lower in book_author or book_author in author_lower
            
            if title_match and author_match:
                logger.info(f"Book found in library: {book_data.get('title')} by {book_data.get('author')}")
                return json.dumps({
                    "in_library": True,
                    "matched_book": _clean_book_data(doc)
                }, indent=2)
        
        logger.info(f"Book NOT found in library: {title} by {author}")
        return json.dumps({"in_library": False})
        
    except Exception as e:
        logger.error(f"Error checking book in library: {str(e)}", exc_info=True)
        return f"Error checking library: {str(e)}"


@tool
def search_user_books_local(config: RunnableConfig, keywords: str, limit: int = 50, offset: int = 0) -> str:
    """Useful to physically search a user's library using one or more keywords.
    This splits the keywords string on spaces in python, and checks if ANY of those keywords
    exist (case-insensitive) in the book's title, author, category, series, OR isbn fields.
    Returns detailed book records (excluding description and imageUrl format) matching the criteria.
    Supports pagination via `limit` (default 50) and `offset` (default 0).
    You DO NOT need to provide a user_id. It is automatically injected."""
    
    logger.info(f"Tool Call: search_user_books_local(keywords='{keywords}', limit={limit}, offset={offset})")
    user_id = config.get("configurable", {}).get("user_id")
    if not user_id:
        return "Error: user_id is missing from the conversational context."
        
    db = get_firestore_client()
    if not db:
        return "Error: Firebase is not configured. Please supply the firebase_credentials.json file in the root directory."
        
    try:
        query = db.collection('users').document(user_id).collection('books')
        docs = query.stream()
        
        # Split keywords
        search_terms = [term.lower().strip() for term in keywords.split() if term.strip()]
        
        books_list = []
        for doc in docs:
            book_data = doc.to_dict()
            
            # Compute a single string containing all searchable fields INCLUDING ISBN
            searchable_text = " ".join([
                str(book_data.get('title', '')),
                str(book_data.get('author', '')),
                str(book_data.get('category', '')),
                str(book_data.get('series', '')),
                str(book_data.get('isbn', '')),
            ]).lower()
            
            # Check if any search term is part of any of text
            matches = any(term in searchable_text for term in search_terms)
            
            if matches:
                books_list.append(_clean_book_data(doc))
                
        # Paginate results
        total_books = len(books_list)
        paginated_books = books_list[offset:offset+limit]
        
        if not paginated_books:
            return f"No books found matching criteria '{keywords}' (Total matched: {total_books}, Offset: {offset})."
            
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
