from dotenv import load_dotenv
load_dotenv()

import os
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

from langgraph.prebuilt import create_react_agent
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


def get_response_from_ai_agent(
    llm_id: str,
    query: list[str],
    allow_search: bool,
    system_prompt: str,
    provider: str
):

    # --- Select LLM ---
    if provider == "Groq":
        llm = ChatGroq(model=llm_id, api_key=GROQ_API_KEY)
        allow_search = False   # 🔥 force disable search for Groq

    elif provider == "OpenAI":
        llm = ChatOpenAI(model=llm_id, api_key=OPENAI_API_KEY)

    else:
        raise ValueError("Invalid provider")

    # --- Tools ---
    tools = [TavilySearch(max_results=2)] if allow_search else []

    # --- Agent ---
    agent = create_react_agent(
        model=llm,
        tools=tools
    )

    # --- Messages ---
    messages = [SystemMessage(content=system_prompt)]
    messages += [HumanMessage(content=m) for m in query]

    state = {"messages": messages}

    response = agent.invoke(state)

    # --- Extract AI response ---
    for msg in reversed(response["messages"]):
        if isinstance(msg, AIMessage):
            return msg.content

    return "No response generated"
