from typing import Annotated, Literal
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from langgraph.prebuilt import ToolNode
from models import get_llm
from tools import duckduckgo_search, ollama_web_search, open_library_isbn_search, get_user_books_from_firebase, get_user_book_details_from_firebase, search_user_books_local, search_book_cover_image, check_book_in_library_by_title

from logger import get_logger

logger = get_logger("book_agent.agent")

# Define the state with message history and current routing objective
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    
# Bind tools to specific agent nodes
web_tools = [duckduckgo_search]  # ollama_web_search deprecated
book_tools = [open_library_isbn_search, get_user_books_from_firebase, get_user_book_details_from_firebase, search_user_books_local, search_book_cover_image, check_book_in_library_by_title]

# We'll use a single routing agent that decides which tool to call.
# This keeps the graph lightweight rather than a heavy supervisor setup.
all_tools = web_tools + book_tools

# Initialize LLM with fallback
# Tools must be bound BEFORE creating the fallback chain inside get_llm
# removed - will be called per request

# The lightweight System Prompt
system_prompt = SystemMessage(content="""Book metadata extraction agent. Research book by ISBN, return JSON.

Tools:
1. Open Library API (primary)
2. DuckDuckGo Search (if data missing - use ONCE with comprehensive query)
3. Firebase (check user library by TITLE+AUTHOR, not just ISBN)
4. Google Books image search (ONLY if Open Library has NO cover images)

EFFICIENCY RULES:
- Call open_library_isbn_search in FIRST turn
- Once you have title+author from Open Library, call check_book_in_library_by_title to check if book is in user's library
- IMPORTANT: Same book can have multiple ISBNs (different editions). Match by title+author, NOT ISBN.
- Check Open Library response for ALL fields
- If ANY critical data missing, call duckduckgo_search ONCE with a COMPREHENSIVE query that asks for ALL missing fields at once
- Example good query: "The Throne of Fire Rick Riordan series number description page count publisher date language"
- Example BAD: Multiple separate searches for each field
- Check Open Library response for cover images (cover_image_small, cover_image_medium, cover_image_large)
- ONLY call search_book_cover_image if ALL Open Library cover URLs are null/missing
- Maximum 3 tool calls total: open_library_isbn_search + check_book_in_library_by_title + 1 comprehensive web search (if needed)

REQUIRED FIELDS (must have values or null):
- title, author, subtitle, series_title, series_number, category, description
- cover_image_url, publisher, publish_date, number_of_pages, language
- rating, rating_count, rating_source, in_my_library

WEB SEARCH STRATEGY:
- If Open Library missing data, create ONE comprehensive query with ALL missing fields
- Extract ALL available data from the single web search result
- Only set to null if truly not found after comprehensive search

Output JSON only, no markdown:

{
  "isbn": "...",
  "title": "Full book title",
  "subtitle": "Subtitle if exists, else null",
  "author": "Author full name(s), comma separated if multiple",
  "series_title": "The name of the series this book belongs to, else null",
  "series_number": "The number of the book in the series (e.g., '1', '2'), else null",
  "category": "Single most relevant primary genre only",
  "description": "Informative 3-4 sentence plot/content description. Do NOT use marketing language.",
  "cover_image_url": "Image URL from Open Library. Use cover_image_large, cover_image_medium, or cover_image_small based on requested size. Prefer HTTPS URLs. Else null.",
  "rating": 0.0,
  "rating_count": 0,
  "rating_source": "Source of the rating, e.g., 'Open Library', 'Goodreads', else null",
  "publisher": "Publisher name or null",
  "publish_date": "Year only e.g. 1954",
  "number_of_pages": 0,
  "language": "two-letter language code e.g. en",
  "in_my_library": true/false
}

RULES:
- Split series_title/series_number
- Use null for missing fields ONLY if not found after comprehensive web search
- All fields required in output
- cover_image_url: Use Open Library URLs first. ONLY call search_book_cover_image if Open Library returns null for ALL sizes
- Web search: Create ONE comprehensive query with ALL missing fields, not multiple separate searches
- Extract maximum data from single web search result
- in_my_library: Use check_book_in_library_by_title with title+author (NOT ISBN) since same book can have multiple ISBNs
- Output JSON only""")

# The Recommendation System Prompt
recommendation_system_prompt = SystemMessage(content="""Book recommendation agent. Recommend based on user library.

EFFICIENCY:
- Call get_user_book_details_from_firebase ONCE
- Analyze received data only
- Web search only for missing series books

Priority:
1. Missing series books
2. Genre/rating matches

Output Markdown:
- Sections: "### Missing from Your Series", "### Based on Your Favorites"
- Format: Title, Author, 1-2 sentence reason
- 3-5 books per section max""")

import datetime
from langchain_core.runnables import RunnableConfig
from models import exponential_backoff_retry

# Initialize LLM once at module level with tools bound
# This ensures the model is only initialized ONCE across all requests
logger.info("Initializing LLM at module level (one-time initialization)")
_cached_llm = get_llm(tools=all_tools)
logger.info("LLM initialized and cached successfully")

def agent_node(state: State, config: RunnableConfig):
    """The main reasoning node that decides whether to answer directly or call a tool."""
    
    # Calculate the exact current time at runtime
    current_time = datetime.datetime.now().strftime("%B %d, %Y %I:%M %p")
    
    # Count how many times duckduckgo_search has been called
    web_search_count = sum(
        1 for msg in state["messages"] 
        if hasattr(msg, 'tool_calls') and msg.tool_calls 
        and any(tc.get('name') == 'duckduckgo_search' for tc in msg.tool_calls)
    )
    
    # Add strong warning if web search already called
    extra_instruction = ""
    if web_search_count >= 1:
        extra_instruction = "\n\n🚨 CRITICAL: You already called duckduckgo_search. DO NOT call it again. Extract ALL data from the previous web search results. Set any remaining missing fields to null and return the complete JSON now."
    
    dynamic_prompt = SystemMessage(content=system_prompt.content + f"\n\nThe current date and time is: {current_time}." + extra_instruction)
    
    # Prepend the system prompt dynamically
    messages = [dynamic_prompt] + state["messages"]
    
    # Use the globally cached LLM (initialized once at module level)
    # Use exponential backoff retry for LLM invocation
    response = exponential_backoff_retry(lambda: _cached_llm.invoke(messages))
    return {"messages": [response]}

def should_continue(state: State) -> Literal["tools", "__end__"]:
    """Determines if the LLM called a tool or finished its response."""
    messages = state["messages"]
    last_message = messages[-1]
    if last_message.tool_calls:
        return "tools"
    return "__end__"

# Create Tool Node
tool_node = ToolNode(all_tools)

# Build Graph
builder = StateGraph(State)

# Add Nodes
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)

# Add Edges
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue)
builder.add_edge("tools", "agent")

def compile_graph():
    """Compiles the standard lookup graph."""
    return builder.compile()

# Build Recommendation Graph
def recommendation_agent_node(state: State, config: RunnableConfig):
    """The reasoning node for book recommendations."""
    current_time = datetime.datetime.now().strftime("%B %d, %Y %I:%M %p")
    dynamic_prompt = SystemMessage(content=recommendation_system_prompt.content + f"\\n\\nThe current date and time is: {current_time}.")
    
    messages = [dynamic_prompt] + state["messages"]
    
    # Use the globally cached LLM (initialized once at module level)
    response = exponential_backoff_retry(lambda: _cached_llm.invoke(messages))
    return {"messages": [response]}

rec_builder = StateGraph(State)
rec_builder.add_node("agent", recommendation_agent_node)
rec_builder.add_node("tools", tool_node)
rec_builder.add_edge(START, "agent")
rec_builder.add_conditional_edges("agent", should_continue)
rec_builder.add_edge("tools", "agent")

def compile_recommendation_graph():
    """Compiles the recommendation graph."""
    return rec_builder.compile()
