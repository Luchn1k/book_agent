import sqlite3
import json
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
import firebase_admin
from firebase_admin import auth
from langgraph.checkpoint.sqlite import SqliteSaver
from agent import compile_graph
from langchain_core.messages import HumanMessage, AIMessage

from logger import get_logger

logger = get_logger("book_agent.main")

import os

BASE_DIR = os.environ.get("BASE_DIR", "")

app = FastAPI(
    title="Lightweight Book Chatbot API",
    description="A chatbot that can search books, internet, and check user books using LangGraph."
)

# Shared SQLite checkpointer memory
conn = sqlite3.connect(os.path.join(BASE_DIR, "memory.db") if BASE_DIR else "memory.db", check_same_thread=False)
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
        if not firebase_admin._apps:
            from firebase_admin import credentials
            creds_path = os.path.join(BASE_DIR, "google-services.json") if BASE_DIR else "google-services.json"
            if os.path.exists(creds_path):
                cred = credentials.Certificate(creds_path)
                firebase_admin.initialize_app(cred)
            else:
                logger.error("Firebase credentials not found! Cannot verify auth tokens.")
                raise Exception("Missing google-services.json")
        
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

@app.get("/")
async def root():
    """Simple health check endpoint."""
    return {"message": "Welcome to the Lightweight Book Chatbot API"}

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest, user_id: str = Depends(get_current_user_id)):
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

@app.get("/history/{thread_id}")
async def get_chat_history(thread_id: str, user_id: str = Depends(get_current_user_id)):
    """
    Endpoint to retrieve the formatted chat history from the checkpointer.
    """
    config = {"configurable": {"thread_id": thread_id}}
    try:
        # Use LangGraph's built-in get_state to retrieve the checkpointed state
        state = agent_app.get_state(config)
        
        if not state or not state.values:
            return {"thread_id": thread_id, "messages": []}
            
        messages = state.values.get("messages", [])
        
        # Format the messages for the frontend/API consumer
        history = []
        for msg in messages:
            # Handle standard LangChain message objects
            msg_type = msg.type if hasattr(msg, "type") else type(msg).__name__
            history.append({
                "role": msg_type,
                "content": msg.content
            })
            
        return {"thread_id": thread_id, "messages": history}
    except Exception as e:
        logger.error(f"Error retrieving history for thread {thread_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to retrieve chat history")

if __name__ == "__main__":
    import uvicorn
    # Lightweight server running on 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)
