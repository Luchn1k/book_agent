import sqlite3
import json
from fastapi import FastAPI, HTTPException, Depends, status, BackgroundTasks
import requests
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from langgraph.checkpoint.sqlite import SqliteSaver
from agent import compile_graph
from langchain_core.messages import HumanMessage, AIMessage
from firebase_init import get_auth, initialize_firebase

from logger import get_logger
from book_search import lookup_book_by_isbn

logger = get_logger("book_agent.main")

import os

BASE_DIR = os.environ.get("BASE_DIR", "")

# Initialize Firebase once at startup
initialize_firebase()

app = FastAPI(
    title="Lightweight Book Chatbot API",
    description="A chatbot that can search books, internet, and check user books using LangGraph."
)

# Shared SQLite checkpointer memory
conn = sqlite3.connect(os.path.join(BASE_DIR, "memory.db") if BASE_DIR else "memory.db", check_same_thread=False)

# Initialize manual tracking tables
_cursor = conn.cursor()
_cursor.execute('''
    CREATE TABLE IF NOT EXISTS threads (
        thread_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        title TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
''')
_cursor.execute('''
    CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        thread_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(thread_id) REFERENCES threads(thread_id)
    )
''')
conn.commit()

memory = SqliteSaver(conn)

# Compile the LangGraph application with memory
agent_app = compile_graph(memory)

# Request Models
class ChatRequest(BaseModel):
    thread_id: str
    message: str
    cerebras_key: str
    ollama_key: str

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

class ChatResponse(BaseModel):
    response: str

class BookLookupRequest(BaseModel):
    isbn: str
    image_size: str = "M"  # S, M, or L

@app.get("/")
async def root():
    """Simple health check endpoint."""
    return {"message": "Welcome to the Lightweight Book Chatbot API"}

@app.post("/book/lookup")
async def book_lookup(req: BookLookupRequest, user_id: str = Depends(get_current_user_id)):
    """
    Look up book information by ISBN.
    Returns structured book data as JSON.
    Image size can be 'S' (small), 'M' (medium), or 'L' (large). Defaults to 'M'.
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
    
    try:
        book_data = lookup_book_by_isbn(req.isbn, req.image_size)
        logger.info(f"Successfully returned book data for ISBN {req.isbn} to user {user_id}")
        return book_data
    except ValueError as e:
        # Book not found
        logger.warning(f"Book not found for ISBN {req.isbn}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Book not found for ISBN: {req.isbn}"
        )
    except requests.exceptions.Timeout:
        logger.error(f"Timeout while looking up ISBN {req.isbn}")
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Request timeout while fetching book data. Please try again."
        )
    except requests.exceptions.RequestException as e:
        logger.error(f"External API error for ISBN {req.isbn}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to fetch data from external book services. Please try again later."
        )
    except Exception as e:
        logger.error(f"Unexpected error looking up book with ISBN {req.isbn}: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing your request."
        )

async def generate_final_title_task(thread_id: str):
    """Generates the final short title based on the first two messages using Gemini."""
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_core.messages import HumanMessage
        from models import exponential_backoff_retry
        
        cursor = conn.cursor()
        cursor.execute("SELECT role, content FROM messages WHERE thread_id = ? ORDER BY created_at ASC LIMIT 4", (thread_id,))
        rows = cursor.fetchall()
        
        msg_history = []
        for r, c in rows:
            if r == "user":
                msg_history.append(f"User: {c}")
            else:
                msg_history.append(f"AI: {c}")
                
        history_text = "\n".join(msg_history)
        
        # Gemma models don't support system messages, so we combine the instruction with the user message
        combined_prompt = f"Generate a very short, concise title (maximum 6 words) for this conversation. Respond ONLY with the title string without quotes analize the full query before generating the title.\n\nConversation:\n{history_text}"
        
        llm = ChatGoogleGenerativeAI(
            model="gemma-3-27b-it",
            temperature=0.2
        )
        
        # Use exponential backoff retry for title generation
        messages = [HumanMessage(content=combined_prompt)]
        response = exponential_backoff_retry(lambda: llm.invoke(messages))
        new_title = str(response.content).replace('"', '').replace("'", "").strip()
        
        cursor.execute("UPDATE threads SET title = ? WHERE thread_id = ?", (new_title, thread_id))
        conn.commit()
    except Exception as e:
        logger.error(f"Failed to generate final title for thread {thread_id}: {e}")

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest, background_tasks: BackgroundTasks, user_id: str = Depends(get_current_user_id)):
    """
    Main chat endpoint.
    Requires a valid Firebase ID token in the "Authorization: Bearer <token>" header.
    Provide a `thread_id` (used by memory checkpointer), and a `message`.
    """
    # Create the config with the thread_id for conversation memory, and dynamically inject API keys
    config = {
        "configurable": {
            "thread_id": req.thread_id, 
            "user_id": user_id,
            "cerebras_key": req.cerebras_key,
            "ollama_key": req.ollama_key
        }
    }
    
    # Initialize state with the new message
    state = {"messages": [("user", req.message)]}
    
    # Save user message manually
    try:
        cursor = conn.cursor()
        
        # Check how many user messages exist BEFORE adding this one
        cursor.execute("SELECT COUNT(*) FROM messages WHERE thread_id = ? AND role = 'user'", (req.thread_id,))
        user_msg_count_row = cursor.fetchone()
        user_msg_count = user_msg_count_row[0] if user_msg_count_row else 0
        
        cursor.execute("INSERT OR IGNORE INTO threads (thread_id, user_id) VALUES (?, ?)", (req.thread_id, user_id))
        cursor.execute("INSERT INTO messages (thread_id, role, content) VALUES (?, 'user', ?)", (req.thread_id, req.message))
        
        # Initial title from first human message
        if user_msg_count == 0:
            initial_title = req.message[:50] + "..." if len(req.message) > 50 else req.message
            cursor.execute("UPDATE threads SET title = ? WHERE thread_id = ?", (initial_title, req.thread_id))
            
        conn.commit()
        
        # After 2nd human message, use Gemini to summarize a final title
        if user_msg_count == 1:
            background_tasks.add_task(generate_final_title_task, req.thread_id)
            
    except Exception as e:
        logger.error(f"Failed to log user message: {e}")
        
    try:
        # Run the agent graph
        result = agent_app.invoke(state, config=config)
        
        # Extract the final AI message
        final_message = result["messages"][-1]
        
        # In some cases (especially with Gemini tools), content comes back as a list of text blocks
        content = final_message.content
        if isinstance(content, list):
            # Extract text from the list of blocks
            content = "\\n".join(block.get("text", "") for block in content if isinstance(block, dict) and "text" in block)
        elif not isinstance(content, str):
            content = str(content)
            
        # Save AI message manually
        try:
            cursor = conn.cursor()
            cursor.execute("INSERT INTO messages (thread_id, role, content) VALUES (?, 'ai', ?)", (req.thread_id, content))
            conn.commit()
        except Exception as e:
            logger.error(f"Failed to log AI message: {e}")
            
        return ChatResponse(response=content)
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Error processing chat request for thread {req.thread_id}: {error_msg}", exc_info=True)
        
        # Soft landing for rate limits and quota exhaustions
        if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg.upper() or "quota" in error_msg.lower() or "rate limit" in error_msg.lower():
            soft_response = "I'm currently receiving too many requests and my AI provider's rate limit has been reached. Please try again in a minute!"
        elif "No active Groq keys" in error_msg:
            soft_response = "I'm temporarily offline because there are no active API keys available. The administrator must configure valid keys."
        else:
            soft_response = "I ran into an unexpected internal error while trying to process your request. Please try again later."
            
        return ChatResponse(response=soft_response)

@app.get("/checkpoint/{thread_id}")
async def get_checkpoint(thread_id: str, user_id: str = Depends(get_current_user_id)):
    """
    Endpoint to inspect the raw checkpoint memory of a thread. 
    Useful for cURL debugging.
    """
    # Query sqlite directly to show raw state
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT checkpoint FROM checkpoints WHERE thread_id = ?", (thread_id,))
        row = cursor.fetchone()
        if row:
            raw_data = row[0]
            if isinstance(raw_data, bytes):
                # Deserialization depends on LangGraph's internal format, often json or pickle
                # For basic viewing, try decoding if it's json, otherwise raw bytes string
                try:
                    return {"thread_id": thread_id, "checkpoint": json.loads(raw_data.decode('utf-8'))}
                except:
                    return {"thread_id": thread_id, "checkpoint": str(raw_data)}
            return {"thread_id": thread_id, "checkpoint": raw_data}
        return {"error": "Thread ID not found in memory."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/threads")
async def get_threads(user_id: str = Depends(get_current_user_id)):
    """
    Endpoint to retrieve active conversation threads for the authenticated user.
    """
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT thread_id, title, created_at FROM threads WHERE user_id = ? ORDER BY created_at DESC", (user_id,))
        rows = cursor.fetchall()
        
        threads = []
        for row in rows:
            threads.append({
                "thread_id": row[0],
                "title": row[1],
                "created_at": row[2]
            })
            
        return {"threads": threads}
    except Exception as e:
        logger.error(f"Error retrieving threads for user {user_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to retrieve threads")

@app.get("/history/{thread_id}")
async def get_chat_history(thread_id: str, user_id: str = Depends(get_current_user_id)):
    """
    Endpoint to retrieve the formatted chat history from the custom tracking table.
    """
    try:
        cursor = conn.cursor()
        # Ensure the thread belongs to the authenticated user
        cursor.execute("SELECT user_id FROM threads WHERE thread_id = ?", (thread_id,))
        row = cursor.fetchone()
        if not row or row[0] != user_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found or access denied.")
            
        # Fetch the messages
        cursor.execute("SELECT role, content FROM messages WHERE thread_id = ? ORDER BY created_at ASC", (thread_id,))
        rows = cursor.fetchall()
        
        history = []
        for msg_row in rows:
            history.append({
                "role": msg_row[0],
                "content": msg_row[1]
            })
            
        return {"thread_id": thread_id, "messages": history}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving history for thread {thread_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to retrieve chat history")

if __name__ == "__main__":
    import uvicorn
    # Lightweight server running on 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)
