import asyncio
import os

from dotenv import load_dotenv
from langgraph.prebuilt import create_react_agent
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_openai import ChatOpenAI
from mcp import ClientSession, StdioServerParameters
from pydantic import SecretStr

load_dotenv()

chat_model = ChatOpenAI(
    model_name="gpt-4o-mini",
    temperature=0.7,
    openai_api_key=SecretStr(os.environ.get("OPENAI_API_KEY")),
)
stdio_server_params = StdioServerParameters(
    command="python",
    args=["/home/shreyas/Programming/Repositories/LLM/langchain-course/servers/weather_server.py"],
)

