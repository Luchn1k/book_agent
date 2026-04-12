from typing import Annotated, Literal
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from langgraph.prebuilt import ToolNode
from models import get_llm
from tools import ollama_web_search, open_library_isbn_search, get_user_books_from_firebase, get_user_book_details_from_firebase, search_user_books_local

from logger import get_logger

logger = get_logger("book_agent.agent")

# Define the state with message history and current routing objective
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    
# Bind tools to specific agent nodes
web_tools = [ollama_web_search]
book_tools = [open_library_isbn_search, get_user_books_from_firebase, get_user_book_details_from_firebase, search_user_books_local]

# We'll use a single routing agent that decides which tool to call.
# This keeps the graph lightweight rather than a heavy supervisor setup.
all_tools = web_tools + book_tools

# Initialize LLM with fallback
# Tools must be bound BEFORE creating the fallback chain inside get_llm
# removed - will be called per request

# The lightweight System Prompt
system_prompt = SystemMessage(content="""You are a strict book metadata extraction agent.
Your ONLY job is to research a given book (usually by ISBN) and return its details as a single, valid JSON object.

You have access to tools to help you find this information:
1. Open Library API to find the book's details - USE THIS FIRST
2. Web Search ONLY if Open Library doesn't have enough information
3. Firebase tools to check if the book is already in the user's library (the `in_my_library` field)

EFFICIENCY RULES:
- Call open_library_isbn_search FIRST. It usually has all the data you need.
- ONLY call ollama_web_search if Open Library is missing CRITICAL information:
  * CRITICAL: title, author, description, category, number_of_pages, publisher, publish_date, language, series_title, series_number, cover_image_url
  * OPTIONAL: subtitle, rating, rating_count, rating_source
- If Open Library has all critical fields, DO NOT call web search. Just set optional fields to null.
- Call search_user_books_local ONCE to check if the book is in the user's library.
- Minimize tool calls. Aim for 2-3 tool calls per request.

Return ONLY the following JSON structure. Do not use markdown blocks unless necessary, but the output must be parseable JSON. Do not write any explanations or other text.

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

CRITICAL RULES:
- `series_title` and `series_number` MUST be split. Do not put "Series Name #1" in `series_title`. These are CRITICAL fields - search web if missing.
- `subtitle`: OPTIONAL. Set to null if not available.
- `rating`, `rating_count`, `rating_source`: OPTIONAL. If not available, set all to null.
- `cover_image_url`: CRITICAL. The Open Library tool returns cover_image_small, cover_image_medium, and cover_image_large. Choose the appropriate one based on the user's requested image size. Search web if all are null.
- `description`: CRITICAL. Use description_text from Open Library if available. Search web if missing.
- `category`: CRITICAL. Derive from subject_list in Open Library data. Pick the most relevant genre. Search web if needed.
- `number_of_pages`: CRITICAL. Search web if Open Library doesn't have it.
- `publisher`, `publish_date`, `language`: CRITICAL. Search web if missing from Open Library.
- `in_my_library`: Use the Firebase tool to search the user's library for this book (by title/author) to see if they already own it.
- Use `null` for any unknown fields. Do not use empty strings `""` for unknown fields.
- ALWAYS ensure ALL fields are present in the JSON, even if they are null.
- ONLY output the JSON.""")

# The Recommendation System Prompt
recommendation_system_prompt = SystemMessage(content="""You are a personalized book recommendation agent.
Your goal is to recommend books to the user based on their current library and preferences.
You have access to tools to help you find this information:
1. Firebase tools to get the user's books and check their ratings/genres (`get_user_books_from_firebase`, `get_user_book_details_from_firebase`).
2. Open Library API / Web Search to find new books to recommend.

Your recommendation strategy MUST follow this exact priority:
Priority 1: Missing Books in Series
- Analyze the user's library. If they own books in a series but are missing subsequent books, recommend the next books in those series first.

Priority 2: Recommendations based on Genres and User Ratings
- Analyze the genres of the books the user has highly rated (or just owns, if no ratings are available).
- Recommend similar books that they do NOT already own.

Output Format:
- ALWAYS return your response in clean, readable Markdown format.
- Use headers for sections (e.g., "### Missing from Your Series", "### Recommendations Based on Your Favorites").
- Include the Book Title, Author, and a short 1-2 sentence reason why you are recommending it.
- DO NOT return JSON. Return ONLY the Markdown text.""")

import datetime
from langchain_core.runnables import RunnableConfig
from models import exponential_backoff_retry

def agent_node(state: State, config: RunnableConfig):
    """The main reasoning node that decides whether to answer directly or call a tool."""
    
    # Calculate the exact current time at runtime
    current_time = datetime.datetime.now().strftime("%B %d, %Y %I:%M %p")
    dynamic_prompt = SystemMessage(content=system_prompt.content + f"\\n\\nThe current date and time is: {current_time}.")
    
    # Prepend the system prompt dynamically
    messages = [dynamic_prompt] + state["messages"]
    
    configurable = config.get("configurable", {})
    
    # Determine which API key and provider to use
    llm_provider = configurable.get("llm_provider", "cerebras")
    if llm_provider == "openrouter":
        api_key = configurable.get("openrouter_key")
    else:
        api_key = configurable.get("cerebras_key")
    
    # Check if LLM is already cached in config
    if "llm_instance" not in configurable:
        logger.info(f"Creating new LLM instance with provider: {llm_provider}")
        llm = get_llm(tools=all_tools, api_key_override=api_key, provider=llm_provider)
        configurable["llm_instance"] = llm
    else:
        llm = configurable["llm_instance"]
        logger.debug("Reusing cached LLM instance")
    
    # Use exponential backoff retry for LLM invocation
    response = exponential_backoff_retry(lambda: llm.invoke(messages))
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
    
    configurable = config.get("configurable", {})
    
    # Determine which API key and provider to use
    llm_provider = configurable.get("llm_provider", "cerebras")
    if llm_provider == "openrouter":
        api_key = configurable.get("openrouter_key")
    else:
        api_key = configurable.get("cerebras_key")
    
    # Check if LLM is already cached in config
    if "llm_instance" not in configurable:
        logger.info(f"Creating new LLM instance for recommendations with provider: {llm_provider}")
        llm = get_llm(tools=all_tools, api_key_override=api_key, provider=llm_provider)
        configurable["llm_instance"] = llm
    else:
        llm = configurable["llm_instance"]
        logger.debug("Reusing cached LLM instance for recommendations")
    
    response = exponential_backoff_retry(lambda: llm.invoke(messages))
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
