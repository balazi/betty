from pathlib import Path

from google.adk.agents import Agent
from google.adk.tools import google_search
from google.adk.tools.agent_tool import AgentTool

# In two grounded bird-question trials, Flash 3.5 took 13.27-13.74 seconds,
# Flash 3.8 took 18.51-21.98 seconds, and Flash Lite took 4.88-6.28 seconds.
# Retain Flash 3.5 for search; the small trial does not establish answer quality.
SEARCH_MODEL = "gemini-3.5-flash"

SEARCH_PROMPT_PATH = Path(__file__).resolve().parent / "search-prompt.txt"

search_agent = Agent(
    name="bird_web_search_agent",
    model=SEARCH_MODEL,
    description="Answers general bird questions and current bird-related trends using Google Search grounding.",
    instruction=SEARCH_PROMPT_PATH.read_text(encoding="utf-8"),
    tools=[google_search],
)

search_agent_tool = AgentTool(agent=search_agent, propagate_grounding_metadata=True)
