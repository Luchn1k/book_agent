from google.adk.agents import Agent
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from tools import (
    comprehensive_research_tool,
    discovery_mega_tool
)
from models import get_model
from logger import get_logger
import datetime

logger = get_logger("book_agent.agent")

# ── Model ──────────────────────────────────────────────────────────────────────
gemma_model = get_model()

# ── Dynamic Prompt Generation ──────────────────────────────────────────────────

def get_book_agent_instruction() -> str:
    """Generates the system instruction with the current date dynamically injected."""
    now = datetime.datetime.now()
    current_date_str = now.strftime("%B %Y")
    
    return f"""You are a Unified Book Management & Discovery Agent. Current Date: {current_date_str}.
You provide high-fidelity metadata and proactive recommendations with minimal latency.

ROLE 1 — ISBN LOOKUP (One-Shot Enrichment)
Input: "Lookup ISBN: <isbn>"
Process: 
Call `comprehensive_research_tool`. Synthesize the metadata.
1. DESCRIPTION: Summarize a professional description using provided web snippets.
2. OWNERSHIP: Decide if `in_my_library` is true by checking potential matches.
Output: Raw JSON ONLY.

ROLE 2 — PROACTIVE RECOMMENDATIONS (Discovery Engine)
Input: "Library recommendation request"
Process:
Call `discovery_mega_tool`. You will receive the user's collection AND external web results.

Discovery Logic:
1. SERIES GAPS: Look at `proactive_discovery_context`. Find books that follow a series in the user's library but ARE NOT in the `user_library_context`.
2. NEW RELEASES: Highlight appropriate new releases found via the discovery tool (which uses the current date context of {current_date_str}).
3. PREFERENCES: Integrate user-provided comment/preferences if available.

OUTPUT: Markdown format with sections:
### 🚨 Missing from Your Series
List sequential books found on the web that aren't in the library yet.

### 🌟 New Releases for You ({current_date_str})
Based on your favorite genres and authors.

### 📚 Personalized Picks
Based on your ratings and library themes.
"""

# ── Unified Agent ──────────────────────────────────────────────────────────────

# We instantiate the agent with the dynamically generated instruction.
book_agent = Agent(
    name="unified_book_agent",
    model=gemma_model,
    instruction=get_book_agent_instruction(),
    tools=[
        comprehensive_research_tool, 
        discovery_mega_tool
    ]
)

# Enable A2A protocol for inter-agent discovery
to_a2a(book_agent)


def get_book_agent() -> Agent:
    return book_agent
