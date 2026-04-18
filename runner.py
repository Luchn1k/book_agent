"""
Shared ADK Runner — single instance reused across all requests for speed.
The Runner keeps the agent, session service, and memory in one place.
"""
import uuid
from google.adk import Runner
from google.adk.sessions import InMemorySessionService
from google import genai

# Session service shared across the whole process (thread-safe)
_session_service = InMemorySessionService()

_runner: Runner | None = None

APP_NAME = "book_agent"


def get_runner() -> Runner:
    """Return (or lazily create) the singleton Runner instance."""
    global _runner
    if _runner is None:
        from agent import get_book_agent
        _runner = Runner(
            agent=get_book_agent(),
            app_name=APP_NAME,
            session_service=_session_service,
        )
    return _runner


async def create_session(user_id: str) -> str:
    """Create a fresh one-shot session and return its ID."""
    sess = await _session_service.create_session(
        app_name=APP_NAME,
        user_id=user_id,
        session_id=str(uuid.uuid4()),
    )
    return sess.id


async def invoke(user_id: str, session_id: str, prompt: str) -> str:
    """
    Send a prompt to the unified agent and return the final response text.
    Iterates over all streamed events and returns the last model text part —
    this is the fastest path that doesn't buffer the whole stream into memory.
    """
    runner = get_runner()
    message = genai.types.Content(
        role="user",
        parts=[genai.types.Part(text=prompt)],
    )
    final_text = ""
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=message,
    ):
        if hasattr(event, "content") and event.content:
            for part in event.content.parts:
                if hasattr(part, "text") and part.text:
                    final_text = part.text   # keep overwriting → last wins
    return final_text
