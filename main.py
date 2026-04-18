import json
import re
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, model_validator
from typing import Optional, Any
from contextlib import asynccontextmanager

from runner import get_runner, create_session, invoke
from firebase_init import get_auth, initialize_firebase
from logger import get_logger
import os

logger = get_logger("book_agent.main")


# ── App lifecycle ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-warm the runner at startup so first request isn't slow."""
    initialize_firebase()
    get_runner()   # instantiates Runner + Agent once
    logger.info("Unified Book Agent ready.")
    yield

app = FastAPI(
    title="Unified Gemma 4 Book Agent",
    description="Google ADK + Gemma 4 + A2A — single unified agent for lookup and recommendations.",
    lifespan=lifespan,
)

security = HTTPBearer()


# ── Auth helper ────────────────────────────────────────────────────────────────

def get_current_user_id(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> str:
    try:
        decoded = get_auth().verify_id_token(credentials.credentials)
        return decoded["uid"]
    except Exception as e:
        logger.error(f"Auth failed: {e}")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="Invalid or expired Firebase ID token.")


# ── Request / Response models (interface unchanged) ────────────────────────────

class BookLookupRequest(BaseModel):
    isbn: str
    image_size: str = "M"


class BookResponse(BaseModel):
    isbn: Optional[str] = None
    title: Optional[str] = None
    subtitle: Optional[str] = None
    author: Optional[str] = None
    series_title: Optional[str] = None
    series_number: Optional[str] = None
    category: Optional[str] = None
    description: Optional[str] = None
    cover_image_url: Optional[str] = None
    rating: Optional[float] = None
    rating_count: Optional[int] = None
    rating_source: Optional[str] = None
    publisher: Optional[str] = None
    publish_date: Optional[Any] = None
    number_of_pages: Optional[int] = 0
    language: Optional[str] = None
    in_my_library: bool = False

    @model_validator(mode="before")
    @classmethod
    def clean_empty_strings(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {k: (None if v == "" else v) for k, v in data.items()}
        return data


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"message": "Unified Book Agent System Ready"}


@app.get("/.well-known/agent-card.json")
async def agent_card():
    """A2A discovery endpoint."""
    card_path = ".well-known/agent-card.json"
    if os.path.exists(card_path):
        with open(card_path) as f:
            return json.load(f)
    return {"id": "unified_book_agent_2026", "name": "Unified Book Agent"}


@app.post("/book/lookup")
async def book_lookup(
    req: BookLookupRequest,
    user_id: str = Depends(get_current_user_id),
):
    """ISBN metadata lookup — returns the stable BookResponse JSON."""
    try:
        session_id = await create_session(user_id)
        prompt = (
            f"Lookup ISBN: {req.isbn}. "
            f"(User Context: {user_id}, Size: {req.image_size})"
        )
        raw = await invoke(user_id, session_id, prompt)

        # Strip optional markdown code fences
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip())
        cleaned = re.sub(r"\s*```$", "", cleaned)

        return BookResponse(**json.loads(cleaned)).model_dump()

    except json.JSONDecodeError as e:
        logger.error(f"JSON parse error in lookup: {e}\nRaw output: {raw[:500]}")
        raise HTTPException(status_code=500, detail="Agent returned malformed JSON.")
    except Exception as e:
        logger.error(f"Lookup error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal error during book lookup.")


@app.post("/book/recommendations")
async def book_recommendations(
    req: Optional[dict] = None,
    user_id: str = Depends(get_current_user_id),
):
    """Personalised recommendations — returns Markdown string."""
    try:
        session_id = await create_session(user_id)
        preferences = (req or {}).get("user_comment", "None")
        prompt = (
            f"User library recommendation request. "
            f"(User: {user_id}, Prefs: {preferences})"
        )
        raw = await invoke(user_id, session_id, prompt)
        return {"recommendations_markdown": raw}

    except Exception as e:
        logger.error(f"Recommendation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal error during recommendations.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
