"""
Book ISBN Lookup Tool
- Searches ISBN using DuckDuckGo + Open Library API
- Uses gemma-3-27b-it via Google Gemini + LangChain to extract structured data
- Outputs a clean JSON with title, author, series, category, description, cover_image_url
"""

import json
import os
import re
import requests
from dotenv import load_dotenv
try:
    from ddgs import DDGS                      # new package name
except ImportError:
    from duckduckgo_search import DDGS         # fallback old name
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from logger import get_logger

logger = get_logger("book_search")

# ── Config ────────────────────────────────────────────────────────────────────
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    logger.error("GEMINI_API_KEY not found in environment")
    raise EnvironmentError("GEMINI_API_KEY not found. Set it in your .env file or environment.")


# ── 1. Search ISBN via DuckDuckGo ─────────────────────────────────────────────
def search_isbn_duckduckgo(isbn: str) -> str:
    """Search DuckDuckGo for book info by ISBN and return raw text snippets."""
    query = f"book ISBN {isbn} title author series description genre"
    logger.info(f"Searching DuckDuckGo for ISBN: {isbn}")
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=6))
        combined = "\n\n".join(
            f"Source: {r.get('href', '')}\nTitle: {r.get('title', '')}\nSnippet: {r.get('body', '')}"
            for r in results
        )
        logger.debug(f"DuckDuckGo search returned {len(results)} results for ISBN: {isbn}")
        return combined
    except Exception as e:
        logger.warning(f"DuckDuckGo search failed for ISBN {isbn}: {e}")
        return ""


def search_series_info(title: str, author: str) -> str:
    """Additional search specifically for series information."""
    query = f'"{title}" "{author}" series "book" order'
    logger.info(f"Searching for series info: {title} by {author}")
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=4))
        combined = "\n\n".join(
            f"Series Info: {r.get('title', '')}\n{r.get('body', '')}"
            for r in results
        )
        logger.debug(f"Series search returned {len(results)} results")
        return combined
    except Exception as e:
        logger.warning(f"Series search failed: {e}")
        return ""


def search_ratings_info(title: str, author: str, isbn: str) -> dict:
    """Search web for book ratings from Goodreads, Google Books, etc."""
    query = f'"{title}" "{author}" rating goodreads "out of 5" reviews'
    logger.info(f"Searching for ratings: {title} by {author}")
    
    rating_data = {
        "web_rating": None,
        "web_rating_count": None,
        "web_source": None
    }
    
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        
        # Look for rating patterns in the results
        import re
        for r in results:
            text = f"{r.get('title', '')} {r.get('body', '')}"
            
            # Pattern 1: "4.5 out of 5" or "4.5/5"
            match = re.search(r'(\d+\.?\d*)\s*(?:out of|\/)\s*5', text, re.IGNORECASE)
            if match:
                rating_data["web_rating"] = float(match.group(1))
                
            # Pattern 2: Look for review counts like "1,234 ratings" or "1.2K reviews"
            count_match = re.search(r'([\d,]+(?:\.\d+)?[KkMm]?)\s*(?:ratings?|reviews?)', text, re.IGNORECASE)
            if count_match:
                count_str = count_match.group(1).replace(',', '')
                if 'K' in count_str.upper():
                    rating_data["web_rating_count"] = int(float(count_str.replace('K', '').replace('k', '')) * 1000)
                elif 'M' in count_str.upper():
                    rating_data["web_rating_count"] = int(float(count_str.replace('M', '').replace('m', '')) * 1000000)
                else:
                    try:
                        rating_data["web_rating_count"] = int(count_str)
                    except:
                        pass
            
            # Identify source
            href = r.get('href', '').lower()
            if 'goodreads' in href:
                rating_data["web_source"] = "Goodreads"
                break
            elif 'google' in href and 'books' in href:
                rating_data["web_source"] = "Google Books"
            elif not rating_data["web_source"]:
                rating_data["web_source"] = "Web Search"
        
        # Ensure both rating and count are present, or both are null
        if rating_data["web_rating"] and not rating_data["web_rating_count"]:
            rating_data["web_rating"] = None
            rating_data["web_source"] = None
        elif rating_data["web_rating_count"] and not rating_data["web_rating"]:
            rating_data["web_rating_count"] = None
            rating_data["web_source"] = None
        
        if rating_data["web_rating"]:
            logger.info(f"Found web rating: {rating_data['web_rating']}/5 from {rating_data['web_source']}")
        
    except Exception as e:
        logger.warning(f"Ratings search failed: {e}")
    
    return rating_data


# ── 2. Fetch from Open Library ────────────────────────────────────────────────
def fetch_open_library(isbn: str, image_size: str = "M") -> dict:
    """Fetch metadata from Open Library API (completely free, no key, no rate limits)."""
    logger.info(f"Fetching Open Library data for ISBN: {isbn}")
    try:
        # Main book data
        url = f"https://openlibrary.org/api/books?bibkeys=ISBN:{isbn}&format=json&jscmd=data"
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        key = f"ISBN:{isbn}"
        if key not in data:
            logger.warning(f"ISBN {isbn} not found in Open Library")
            return {}

        book = data[key]
        cover = book.get("cover", {})
        authors = book.get("authors", [])
        subjects = book.get("subjects", [])
        excerpts = book.get("excerpts", [])

        # Try to get description from notes or excerpts
        description = ""
        if isinstance(book.get("notes"), dict):
            description = book["notes"].get("value", "")
        elif isinstance(book.get("notes"), str):
            description = book["notes"]
        elif excerpts:
            description = excerpts[0].get("text", "")

        # Try to get series info, ratings, and richer description from works endpoint
        series = None
        rating = None
        rating_count = None
        works = book.get("works", [])
        if works:
            try:
                work_key = works[0].get("key", "")
                work_url = f"https://openlibrary.org{work_key}.json"
                work_resp = requests.get(work_url, timeout=8)
                work_resp.raise_for_status()
                work_data = work_resp.json()
                
                # Get series information
                series_list = work_data.get("series", [])
                if series_list:
                    series = series_list[0] if isinstance(series_list[0], str) else None
                
                # Also try to get a richer description from work
                if not description:
                    work_desc = work_data.get("description", "")
                    if isinstance(work_desc, dict):
                        description = work_desc.get("value", "")
                    elif isinstance(work_desc, str):
                        description = work_desc
                
                # Fetch ratings from ratings endpoint
                try:
                    work_id = work_key.split("/")[-1]
                    ratings_url = f"https://openlibrary.org/works/{work_id}/ratings.json"
                    ratings_resp = requests.get(ratings_url, timeout=5)
                    ratings_resp.raise_for_status()
                    ratings_data = ratings_resp.json()
                    
                    # Calculate average rating
                    summary = ratings_data.get("summary", {})
                    avg_rating = summary.get("average")
                    count = summary.get("count", 0)
                    
                    # Only set rating if both average and count are valid
                    if avg_rating and count > 0:
                        rating = round(avg_rating, 2)
                        rating_count = count
                        logger.debug(f"Found rating {rating}/5 from {rating_count} reviews for ISBN {isbn}")
                except Exception as e:
                    logger.debug(f"Failed to fetch ratings for ISBN {isbn}: {e}")
                    
            except Exception as e:
                logger.debug(f"Failed to fetch work data for ISBN {isbn}: {e}")

        # Select cover image based on size parameter
        size_map = {"S": "small", "M": "medium", "L": "large"}
        preferred_size = size_map.get(image_size.upper(), "medium")
        
        cover_url = ""
        if preferred_size == "large":
            cover_url = cover.get("large") or cover.get("medium") or cover.get("small") or ""
        elif preferred_size == "small":
            cover_url = cover.get("small") or cover.get("medium") or cover.get("large") or ""
        else:  # medium
            cover_url = cover.get("medium") or cover.get("large") or cover.get("small") or ""
        
        logger.debug(f"Successfully fetched Open Library data for ISBN: {isbn}")
        return {
            "title": book.get("title", ""),
            "subtitle": book.get("subtitle", ""),
            "author": ", ".join(a.get("name", "") for a in authors),
            "subjects": [s.get("name", s) if isinstance(s, dict) else s for s in subjects],
            "cover_image_url": cover_url,
            "description": description,
            "series": series,
            "rating": rating,
            "rating_count": rating_count,
            "publishers": [p.get("name", "") for p in book.get("publishers", [])],
            "publish_date": book.get("publish_date", ""),
            "number_of_pages": book.get("number_of_pages", ""),
        }

    except requests.exceptions.RequestException as e:
        logger.error(f"Open Library API request failed for ISBN {isbn}: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error fetching Open Library data for ISBN {isbn}: {e}")
        raise


# ── 3. Use Gemini gemma-3-27b-it to extract final JSON ───────────────────────
def extract_with_gemini(isbn: str, ddg_text: str, ol_data: dict, series_text: str, image_size: str = "M") -> dict:
    """Use Gemini gemma-3-27b-it via LangChain to extract structured book data."""
    logger.info(f"Extracting structured data with gemma-3-27b-it for ISBN: {isbn}")

    llm = ChatGoogleGenerativeAI(
        model="gemma-3-27b-it",
        google_api_key=GEMINI_API_KEY,
        temperature=0.1,
    )

    prompt = f"""You are a book metadata extraction expert. Extract accurate book data from the sources below.

ISBN: {isbn}

## Source 1 - Open Library (structured data):
{json.dumps(ol_data, indent=2)}

## Source 2 - Web Search Snippets (DuckDuckGo):
{ddg_text[:3500]}

## Source 3 - Series-Specific Search Results:
{series_text[:2000]}

Return ONLY this JSON. No markdown, no explanation, no code fences — raw JSON only:
{{
  "isbn": "{isbn}",
  "title": "Full book title",
  "subtitle": "Subtitle if exists, else null",
  "author": "Author full name(s), comma separated if multiple",
  "series": "Series name with optional book number if part of a series. Format: 'Series Name' or 'Series Name #N'. Analyze all sources carefully. Else null.",
  "category": "Single most relevant primary genre only (e.g. Fantasy, Horror, Romance, Thriller, Science Fiction, Biography, History, Self-Help, Mystery, Literary Fiction)",
  "description": "Informative 2-3 sentence plot/content description from the web snippets or Open Library. Do NOT use marketing language.",
  "cover_image_url": "Use the Open Library cover URL as-is, prefer the -L.jpg version. Else null.",
  "rating": {ol_data.get("rating", "null")},
  "rating_count": {ol_data.get("rating_count", "null")},
  "rating_source": "{ol_data.get("rating_source", "")}",
  "publisher": "Publisher name or null",
  "publish_date": "Year only e.g. 1954",
  "number_of_pages": 0,
  "language": "two-letter language code e.g. en"
}}

Rules:
- "category" = ONE single genre only, the most accurate primary genre
- "series" = CRITICAL: Analyze ALL three sources carefully. Look for:
  * Explicit series mentions in web snippets and Open Library data
  * Book order indicators: "Book 1", "#1", "first book", "volume 1", "part 1"
  * Collection names: If the title suggests it's part of a collection (e.g., "Case-Book of...", "Adventures of..."), identify the main series name
  * For well-known series, include the series name even if no explicit number is found
  * Format: "Series Name" or "Series Name #N" where N is the book number
- "description" = describe the actual story/content, 2-3 sentences, no taglines
- "rating", "rating_count", and "rating_source" = use the values from Open Library data provided above (these are already merged from web sources), do not modify
- Use null for any unknown field, never use empty string ""
- Return ONLY the JSON object, nothing else
"""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        raw = response.content.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        parsed_data = json.loads(raw)
        logger.debug(f"Successfully extracted structured data for ISBN: {isbn}")
        return parsed_data
    except json.JSONDecodeError as e:
        logger.warning(f"Could not parse Gemini JSON response for ISBN {isbn}: {e}. Falling back to Open Library data")
        ol_data["isbn"] = isbn
        return ol_data
    except Exception as e:
        logger.error(f"Gemini extraction failed for ISBN {isbn}: {e}")
        raise


# ── 4. Main lookup function ───────────────────────────────────────────────────
def lookup_book_by_isbn(isbn: str, image_size: str = "M") -> dict:
    """Full pipeline: DuckDuckGo + Open Library + Gemini → structured JSON."""
    isbn = isbn.strip().replace("-", "")
    logger.info(f"Starting book lookup for ISBN: {isbn} with image size: {image_size}")
    
    try:
        ddg_text = search_isbn_duckduckgo(isbn)
        ol_data  = fetch_open_library(isbn, image_size)
        
        if not ol_data:
            logger.warning(f"No data found for ISBN: {isbn}")
            raise ValueError(f"Book with ISBN {isbn} not found")
        
        # Additional series-specific search using title and author
        title = ol_data.get("title", "")
        author = ol_data.get("author", "")
        series_text = ""
        if title and author:
            series_text = search_series_info(title, author)
        
        # Search for ratings from web sources
        web_ratings = search_ratings_info(title, author, isbn)
        
        # Merge ratings: prefer web ratings if available, fallback to Open Library
        # Ensure both rating and rating_count are present together
        final_rating = web_ratings.get("web_rating") or ol_data.get("rating")
        final_rating_count = web_ratings.get("web_rating_count") or ol_data.get("rating_count")
        rating_source = web_ratings.get("web_source") if web_ratings.get("web_rating") else "Open Library"
        
        # If rating is null but count exists, or vice versa, set both to null
        if final_rating is None or final_rating_count is None:
            final_rating = None
            final_rating_count = None
            rating_source = None
        
        ol_data["rating"] = final_rating
        ol_data["rating_count"] = final_rating_count
        ol_data["rating_source"] = rating_source
        
        book = extract_with_gemini(isbn, ddg_text, ol_data, series_text, image_size)
        logger.info(f"Successfully completed book lookup for ISBN: {isbn}")
        return book
    except Exception as e:
        logger.error(f"Book lookup failed for ISBN {isbn}: {e}")
        raise





