from typing import Annotated, Literal
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from langgraph.prebuilt import ToolNode
from models import get_llm
from tools import ollama_web_search, open_library_isbn_search, get_user_books_from_firebase, get_user_book_details_from_firebase, search_user_books_local, search_book_cover_image

from logger import get_logger

logger = get_logger("book_agent.agent")

# Define the state with message history and current routing objective
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    
# Bind tools to specific agent nodes
web_tools = [ollama_web_search]
book_tools = [open_library_isbn_search, get_user_books_from_firebase, get_user_book_details_from_firebase, search_user_books_local, search_book_cover_image]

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
2. Web Search (only if critical data missing)
3. Firebase (check user library)
4. Google Books image search (ONLY if Open Library has NO cover images)

EFFICIENCY:
- Call open_library_isbn_search + search_user_books_local in PARALLEL
- Check Open Library response for cover images (cover_image_small, cover_image_medium, cover_image_large)
- ONLY call search_book_cover_image if ALL Open Library cover URLs are null/missing
- Web search ONLY if missing: title, author, description, category, pages, publisher, date, language, series
- All parallel operations in ONE turn
- Target: 2-3 tool calls max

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
- Use null for missing fields (never "")
- All fields required in output
- cover_image_url: Use Open Library URLs first. ONLY call search_book_cover_image if Open Library returns null for ALL sizes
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
    dynamic_prompt = SystemMessage(content=system_prompt.content + f"\\n\\nThe current date and time is: {current_time}.")
    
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
