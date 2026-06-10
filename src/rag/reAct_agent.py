"""
ReAct agent setup for document retrieval and question answering.
"""

import os

from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

from src.config.settings import Config
from src.llms.openai import llm
from src.rag.retriever_setup import get_retriever

config = Config()

def get_dynamic_agent():
    """
    Creates a fresh ReAct agent executor on demand.
    Ensures the agent uses the latest retriever (e.g. after a document upload)
    rather than a stale dummy vectorstore from server startup.
    """
    # Fetch the latest retriever tool dynamically
    tools = [get_retriever()]

    # Create ReAct agent prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", config.prompt("system_prompt")),
        ("human", "{input}"),
        ("ai", "{agent_scratchpad}")
    ])

    # Initialize the ReAct agent
    react_agent = create_react_agent(llm, tools, prompt)
    
    # Initialize the executor with robust configuration for open-weight models
    agent_executor = AgentExecutor(
        agent=react_agent,
        tools=tools,
        handle_parsing_errors=True,  # Crucial for Gemini/Gemma formatting issues
        max_iterations=3,            # Prevent infinite loops
        early_stopping_method="generate", # Force a final generation instead of crashing on max_iters
        verbose=True,
        return_intermediate_steps=True
    )
    
    return agent_executor
