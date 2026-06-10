"""
Graph builder module for the adaptive RAG system.
"""

import re

from langchain_community.tools import TavilySearchResults
from langchain_core.messages import AIMessage
from langchain_core.prompts import PromptTemplate
from langgraph.constants import START, END
from langgraph.graph.state import StateGraph

from src.rag.retriever_setup import get_retriever
from src.rag.reAct_agent import get_dynamic_agent
from src.config.settings import Config
from src.llms.openai import llm
from src.models.state import State
from src.models.route_identifier import RouteIdentifier
from src.models.verification_result import VerificationResult
from src.models.final_response import FinalResponse
from src.tools.graph_tools import routing_tool, doc_tool

config = Config()


def _extract_content_str(content) -> str:
    """Flatten Gemini multi-part content (list) to a plain string."""
    if isinstance(content, list):
        return " ".join(
            part if isinstance(part, str) else part.get("text", "")
            for part in content
        )
    return str(content)


# Node implementations
def query_classifier(state: State):
    """
    Classify the query to determine if it's related to indexed documents.
    Uses plain text generation + regex parsing instead of with_structured_output
    for reliable compatibility with Gemma models.
    """
    question = _extract_content_str(state["messages"][-1].content)
    print(f"\n--- [query_classifier] Analyzing Query: '{question}' ---")
    retriever = get_retriever()
    context = retriever.invoke(question)
    print("docs received from Qdrant")

    classify_prompt = PromptTemplate(
        template=config.prompt("classify_prompt"),
        input_variables=["question", "context"]
    )
    
    # Use the Pydantic model for structured output
    structured_llm = llm.with_structured_output(RouteIdentifier)
    chain = classify_prompt | structured_llm

    route_name = "general"  # safe default
    try:
        result = chain.invoke({"question": question, "context": context})
        
        # Verify the structured response
        if isinstance(result, RouteIdentifier):
            route_name = result.route
            print(f"[query_classifier] Cleanly parsed route: {route_name}")
        else:
            print(f"Classifier did not return RouteIdentifier model. Fallback to general.")
            
    except Exception as e:
        print(f"Warning: Classifier structured LLM call failed ({e}). Defaulting to 'general'.")

    print(f"[query_classifier] Final Routing Decision: -> {route_name}")
    return {"messages": state["messages"], "route": route_name, "latest_query": question}


def general_llm(state: State):
    """
    Fetch general common knowledge result from the LLM.

    Args:
        state (State): The current state of the graph.

    Returns:
        dict: Updated messages from LLM.
    """
    print("\n--- [general_llm] Generating General Knowledge Answer ---")

    # Sanitize message history: Gemini requires all message content to be a plain string.
    # If a previous AIMessage has a list as content (Gemini multi-part response),
    # flatten it to a single string to avoid a 500 InternalServerError.
    sanitized_messages = []
    for msg in state["messages"]:
        content = msg.content
        if isinstance(content, list):
            # Flatten list of content parts into a single string
            content = " ".join(
                part if isinstance(part, str) else part.get("text", "")
                for part in content
            )
        sanitized_messages.append(msg.__class__(content=content))

    # Apply the same structured output pattern used in 'generate'
    structured_llm = llm.with_structured_output(FinalResponse)
    
    try:
        result = structured_llm.invoke(sanitized_messages)
        if isinstance(result, FinalResponse):
            result_content = result.answer
            print(f"[general_llm] Successfully parsed FinalResponse of length: {len(result_content)} chars")
        else:
            print("[general_llm] Did not return FinalResponse model. Fallback to general error.")
            result_content = "An error occurred formatting the response."
    except Exception as e:
        print(f"Warning: General LLM structured call failed ({e}).")
        # Fallback to standard invoke if structured output completely fails for some reason
        try:
            fallback_result = llm.invoke(sanitized_messages)
            result_content = _extract_content_str(fallback_result.content)
            print(f"[general_llm] Fallback generated response length: {len(result_content)} chars")
        except Exception as fallback_e:
             print(f"Warning: General LLM fallback call also failed ({fallback_e}).")
             result_content = "Sorry, I could not generate an answer at this time."

    return {"messages": AIMessage(content=result_content)}


def retriever_node(state: State):
    """
    Retrieve documents using the dynamic ReAct agent.
    Falls back to direct vector store retrieval if the agent fails or crashes.
    """
    query = state["latest_query"]
    print(f"\n--- [retriever_node] Invoking dynamic ReAct agent for: '{query}' ---")

    try:
        # Create a fresh agent to ensure it has the latest document tools
        agent = get_dynamic_agent()
        result = agent.invoke({"input": query})
        
        # The agent output is usually in 'output'
        content = result.get("output", "")
        if not content and "intermediate_steps" in result:
            # If output is empty but we have steps, try to salvage
            steps = result["intermediate_steps"]
            if steps:
                content = str(steps[-1][1]) # Last tool result
        
        if not content:
            raise ValueError("Agent returned empty output")
            
        content = _extract_content_str(content)
        print(f"[retriever_node] Agent succeeded, retrieved {len(content)} chars.")
        
    except Exception as e:
        print(f"[retriever_node] Agent failed ({e}). Falling back to direct retrieval.")
        try:
            # Safe fallback: bypass agent and just do a single vector search
            retriever_tool = get_retriever()
            content = retriever_tool.invoke(query)
            content = _extract_content_str(content)
            print(f"[retriever_node] Fallback retrieval succeeded, {len(content)} chars.")
        except Exception as fallback_e:
            print(f"[retriever_node] Fallback retrieval also failed: {fallback_e}")
            content = "No relevant documents found."

    return {"messages": [AIMessage(content=content)]}


def grade(state: State):
    """
    Grade retrieved documents for relevance using plain text parsing.
    Avoids with_structured_output for Gemma model compatibility.
    """
    grading_prompt = PromptTemplate(
        template=config.prompt("grading_prompt"),
        input_variables=["question", "context"]
    )
    context = _extract_content_str(state["messages"][-1].content)
    question = state["latest_query"]
    print(f"\n--- [grade] Grading relevance of {len(context)} chars of context against query ---")

    # Use the Pydantic model for structured output
    structured_llm = llm.with_structured_output(VerificationResult)
    chain_graded = grading_prompt | structured_llm
    
    binary_score = "no"  # safe default: re-retrieve
    try:
        result = chain_graded.invoke({"question": question, "context": context})
        
        if isinstance(result, VerificationResult):
            binary_score = "yes" if result.faithful else "no"
            print(f"[grade] Parsed output - Faithful: {result.faithful} | Explanation: {result.explanation}")
        else:
             print(f"Grader did not return VerificationResult model. Fallback to 'no'.")
             
    except Exception as e:
        print(f"Warning: Grading structured LLM call failed ({e}). Defaulting to 'no'.")

    print(f"[grade] Final Decision: -> {binary_score}")
    return {"messages": state["messages"], "binary_score": binary_score}


def rewrite_query(state: State):
    """
    Rewrite the query to get better retrieval results.

    Args:
        state (State): State of the question.

    Returns:
        dict: Updated latest_query.
    """
    query = state["latest_query"]
    rewrite_prompt = PromptTemplate(
        template=config.prompt("rewrite_prompt"),
        input_variables=["query"]
    )
    chain = rewrite_prompt | llm
    result = chain.invoke({"query": query})
    print(f"[rewrite_query] Original: '{query}' -> Rewritten: '{result.content}'")

    return {
        "latest_query": result.content
    }


def generate(state: State):
    """
    Generate the final answer for the user using structured output.

    Args:
        state (State): State of the question.

    Returns:
        dict: Generated response.
    """
    context = state["messages"][-1].content
    question = state["latest_query"]
    print(f"\n--- [generate] Generating final answer based on {len(context)} chars of context ---")

    generate_prompt = PromptTemplate(
        template=config.prompt("generate_prompt"),
        input_variables=["context", "question"]
    )

    # Use the Pydantic model to enforce a clean text response
    structured_llm = llm.with_structured_output(FinalResponse)
    generate_chain = generate_prompt | structured_llm
    
    try:
        result = generate_chain.invoke({"context": context, "question": question})
        if isinstance(result, FinalResponse):
            final_content = result.answer
            print(f"[generate] Successfully parsed FinalResponse of length: {len(final_content)}")
        else:
            print("Generate did not return FinalResponse model. Fallback to raw output.")
            final_content = "An error occurred formatting the response."
    except Exception as e:
        print(f"Warning: Generate structured LLM call failed ({e}).")
        final_content = "Sorry, I could not generate a clean response from the context."

    return {"messages": [{"role": "assistant", "content": final_content}]}


def web_search(state: State):
    """
    Search the web for the rewritten query.

    Args:
        state (State): The current state of the graph.

    Returns:
        dict: Search results as messages.
    """
    # Initialize the Tavily tool
    search_tool = TavilySearchResults()

    # Search a query
    result = search_tool.invoke(state["latest_query"])

    contents = [item["content"] for item in result if "content" in item]
    print(contents)

    return {
        "messages": [{"role": "assistant", "content": "\n\n".join(contents)}]
    }


# Build the graph
graph = StateGraph(State)

graph.add_node("query_analysis", query_classifier)
graph.add_node("retriever", retriever_node)
graph.add_node("grade", grade)
graph.add_node("generate", generate)
graph.add_node("rewrite", rewrite_query)
graph.add_node("web_search", web_search)
graph.add_node("general_llm", general_llm)

graph.add_edge(START, "query_analysis")
graph.add_edge("web_search", "generate")
graph.add_edge("retriever", "grade")
graph.add_edge("rewrite", "retriever")
graph.add_conditional_edges("query_analysis", routing_tool)
graph.add_conditional_edges("grade", doc_tool)
graph.add_edge("generate", END)
graph.add_edge("general_llm", END)

builder = graph.compile()

