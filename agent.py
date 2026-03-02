from typing import Annotated, Literal
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from langgraph.prebuilt import ToolNode
from models import get_llm
from tools import ollama_web_search, open_library_search, get_user_books_from_firebase, get_user_book_details_from_firebase, search_user_books_local

from logger import get_logger

logger = get_logger("book_agent.agent")

# Define the state with message history and current routing objective
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    
# Bind tools to specific agent nodes
web_tools = [ollama_web_search]
book_tools = [open_library_search, get_user_books_from_firebase, get_user_book_details_from_firebase, search_user_books_local]

# We'll use a single routing agent that decides which tool to call.
# This keeps the graph lightweight rather than a heavy supervisor setup.
all_tools = web_tools + book_tools

# Initialize LLM with fallback
# Tools must be bound BEFORE creating the fallback chain inside get_llm
# removed - will be called per request

# The lightweight System Prompt
system_prompt = SystemMessage(content="""You are a helpful, lightweight book assistant.
You can help users find books on the internet using Ollama Web Search, or query the Open Library API.
You can also check what books the user already owns using the Firebase tool.
CRITICAL INSTRUCTION: You MUST NOT answer any questions or perform any tasks that are not directly related to books, literature, or reading. If the user asks about something else, politely decline and remind them you are a book assistant.
Before answering, analyze the tool results completely. Do not contradict yourself or list a series as incomplete if the tool results show the user owns all the books in that series. Structure your responses logically.
Always format your responses in rich Markdown (e.g., use bolding, bullet points, and headers).
Always answer concisely and accurately.""")

def agent_node(state: State):
    """The main reasoning node that decides whether to answer directly or call a tool."""
    # Prepend the system prompt dynamically to the messages
    messages = [system_prompt] + state["messages"]
    llm = get_llm(tools=all_tools)  # fresh key each request
    response = llm.invoke(messages)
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

builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "agent")

builder.add_conditional_edges("agent", should_continue)

builder.add_edge("tools", "agent")

# We don't compile with a checkpointer yet because we need to inject the SQLiteSaver at runtime from FastAPI
# We will expose a builder function

def compile_graph(checkpointer):
    """Compiles the graph with the given SQLite saver checkpointer."""
    return builder.compile(checkpointer=checkpointer)
