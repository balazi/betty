import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.sessions import InMemorySessionService
from toolbox_core import ToolboxSyncClient

from .datastore import search_store_documents
from .search_agent import search_agent_tool

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# Use this service with a custom Runner. For the ADK web runner, pass
# --session_service_uri memory:// so sessions remain in memory.
session_service = InMemorySessionService()

# Retain Flash 3.5 for the root agent; it supported grounded search and was faster
# than Flash 3.8 in two bird-question trials. Flash Lite was faster in those trials.
MODEL = "gemini-3.5-flash"

PROMPT_PATH = Path(__file__).resolve().parent / "agent-prompt.txt"

db_client = ToolboxSyncClient(os.environ.get("TOOLBOX_URL", "http://127.0.0.1:5000"))
get_product_price = db_client.load_tool("get-product-price")

root_agent = Agent(
    name="bettys_bird_boutique_agent",
    model=MODEL,
    description="Customer service assistant for Betty's Bird Boutique. Answers questions about birds, store hours and history, and product prices.",
    instruction=PROMPT_PATH.read_text(encoding="utf-8"),
    tools=[
        get_product_price,
        search_store_documents,
        search_agent_tool,
    ],
)
