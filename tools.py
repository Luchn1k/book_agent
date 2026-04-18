import json
import os
import time
from typing import List, Dict, Any, Optional
from google.adk.tools import FunctionTool
from ddgs import DDGS
import datetime
import requests
from firebase_init import get_firestore_client

from logger import get_logger

logger = get_logger("book_agent.tools")

# --- Internal Helper Functions (Private) ---

def _get_ol_data(isbn: str) -> dict:
    try:
        url = f"https://openlibrary.org/api/books?bibkeys=ISBN:{isbn}&format=json&jscmd=data"
        response = requests.get(url, timeout=5)
        return response.json()
    except Exception as e:
        logger.error(f"Open Library fetch failed: {e}")
        return {}

def _get_google_cover(title: str, author: str) -> Optional[str]:
    try:
        url = f"https://www.googleapis.com/books/v1/volumes?q=intitle:{title}+inauthor:{author}&maxResults=1"
        response = requests.get(url, timeout=5)
        data = response.json()
        if "items" in data:
            image_links = data["items"][0]["volumeInfo"].get("imageLinks", {})
            return image_links.get("thumbnail") or image_links.get("smallThumbnail")
    except Exception as e:
        logger.error(f"Google cover fetch failed: {e}")
    return None

def _get_ddg_context(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        if not results:
            return "No web context found."
        return "\n".join([f"Source: {r.get('title')}\nSnippet: {r.get('body')}" for r in results])
    except Exception as e:
        logger.error(f"DDG search failed: {e}")
        return f"Web search error: {str(e)}"

def _search_firebase_broad(user_id: str, query: str) -> List[dict]:
    try:
        db = get_firestore_client()
        books_ref = db.collection('users').document(user_id).collection('books')
        docs = books_ref.stream()
        results = []
        k_list = query.lower().split()
        for doc in docs:
            b = doc.to_dict()
            text = f"{b.get('title','')} {b.get('author','')}".lower()
            if any(k in text for k in k_list):
                results.append(b)
        return results[:5]
    except Exception as e:
        logger.error(f"Firebase broad search failed: {e}")
        return []

# --- Mega-Tools (Publicly exposed to ADK) ---

def _comprehensive_research_tool(user_id: str, isbn: str, query: str = "") -> str:
    """
    Consolidated one-shot tool for book research and enrichment.
    Returns Open Library data, fallback Google cover, DDG web context, and potential matches from user library.
    """
    logger.info(f"Mega-Tool: comprehensive_research(isbn={isbn}, query='{query}')")
    
    ol_raw = _get_ol_data(isbn)
    ol_key = f"ISBN:{isbn}"
    ol_book = ol_raw.get(ol_key, {})
    
    title = ol_book.get("title") or query
    author = " ".join([a.get("name", "") for a in ol_book.get("authors", [])]) or query
    
    cover_url = ol_book.get("cover", {}).get("large") or ol_book.get("cover", {}).get("medium")
    if not cover_url and title:
        cover_url = _get_google_cover(title, author)
        
    search_q = f"book {title} {author} description and details"
    web_context = _get_ddg_context(search_q)
    
    library_matches = _search_firebase_broad(user_id, title or query)
    
    results = {
        "open_library_data": ol_book,
        "enriched_cover_url": cover_url,
        "web_search_context": web_context,
        "potential_library_matches": library_matches,
        "notes": "Analyze web_search_context to synthesize a high-quality description and potential_library_matches to determine ownership."
    }
    
    return json.dumps(results, indent=2)

comprehensive_research_tool = FunctionTool(func=_comprehensive_research_tool)

def _discovery_mega_tool(user_id: str, preferences: str = "") -> str:
    """
    Consolidated one-shot discovery engine.
    Analyzes user library context and identifies series gaps/genre interests via web search.
    """
    logger.info(f"Mega-Tool: discovery_mega_tool(user_id={user_id})")
    try:
        db = get_firestore_client()
        books_ref = db.collection('users').document(user_id).collection('books')
        docs = list(books_ref.stream())
        all_books = [doc.to_dict() for doc in docs]
        
        # 1. Identify "Interest Anchors" (Series, Authors, Genres)
        # We'll take the top few items to avoid overloading the web search
        anchors = []
        for b in all_books[:5]:
            anchors.append({
                "title": b.get("title"),
                "author": b.get("author"),
                "series": b.get("series_title"),
                "category": b.get("category")
            })
            
        # 2. Proactive Discovery (Next in Series / New Releases)
        now = datetime.datetime.now()
        current_month_year = now.strftime("%B %Y")
        
        discovery_queries = []
        for a in anchors:
            if a.get("series"):
                discovery_queries.append(f"next book in series {a['series']} after {a['title']}")
            if a.get("category"):
                discovery_queries.append(f"top new releases in {a['category']} {current_month_year}")
        
        # Limit proactive searches to save time (max 3)
        discovery_results = []
        for q in discovery_queries[:3]:
            discovery_results.append({
                "query": q,
                "context": _get_ddg_context(q)
            })
            
        # 3. Target Preference matches (existing library only)
        targeted_matches = []
        if preferences:
            keywords = preferences.lower().split()
            for b in all_books:
                text = f"{b.get('title','')} {b.get('author','')} {b.get('category','')}".lower()
                if any(k in text for k in keywords):
                    targeted_matches.append(b)
        
        results = {
            "user_library_context": all_books[:30],
            "proactive_discovery_context": discovery_results,
            "targeted_preference_matches": targeted_matches[:10],
            "current_date": current_month_year,
            "notes": "Compare user_library_context against proactive_discovery_context to find entries not in library."
        }
        return json.dumps(results, indent=2)
    except Exception as e:
        logger.error(f"Discovery Mega-Tool failed: {e}")
        return json.dumps({"error": str(e)})

discovery_mega_tool = FunctionTool(func=_discovery_mega_tool)
