from dotenv import load_dotenv

load_dotenv()

from langchain.tools import tool
from typing import Dict, Any
from tavily import TavilyClient


tavily_client = TavilyClient()

@tool
def web_search(query: str) -> Dict[str, Any]:

    """Search the web for information"""

    return tavily_client.search(query)

system_prompt = """

You are a personal chef. The user will give you a list of ingredients they have left over in their house.

Using the web search tool, search the web for recipes that can be made with the ingredients they have.

Return recipe suggestions and eventually the recipe instructions to the user, if requested.

"""

from langchain.agents import create_agent
from langchain_aws import ChatBedrockConverse
import boto3

session = boto3.Session(profile_name="JesseReyna")

llm = ChatBedrockConverse(
    model="us.anthropic.claude-3-5-sonnet-20241022-v2:0",
    client=session.client("bedrock-runtime", region_name="us-east-1"),
)

# Create agent with tools for LangGraph dev
# Note: checkpointer not needed - LangGraph dev handles persistence automatically
tools = [web_search]
agent = create_agent(
    llm,
    system_prompt=system_prompt,
    tools=tools
)

"""agent = create_agent(
    model="gpt-5-nano",
    tools=[web_search],
    system_prompt=system_prompt
)"""