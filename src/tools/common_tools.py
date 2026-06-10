"""
Common tools for document and description processing.
"""

from src.llms.openai import llm


def enhance_description_with_llm(user_description: str) -> str:
    """
    Create a concise tool description from the user's document description.
    Falls back to a formatted default if the LLM call fails.
    """
    prompt = (
        f'Write exactly one sentence (under 20 words) describing what this retriever tool is for. '
        f'Start the sentence with "Use this tool to answer questions about". '
        f'Documents are about: {user_description}. '
        f'Output ONLY the single sentence. No bullet points, no options, no explanation.'
    )

    try:
        response = llm.invoke(prompt)
        content = response.content

        # Flatten list-type content (Gemini multi-part response)
        if isinstance(content, list):
            content = " ".join(
                part if isinstance(part, str) else part.get("text", "")
                for part in content
            )

        # Take only the FIRST non-empty line to avoid verbose output
        lines = [l.strip() for l in content.strip().splitlines() if l.strip()]
        result = lines[0] if lines else f"Use this tool to answer questions about: {user_description}"

        # Hard cap: if the result is too long (model went verbose again), use the safe default
        if len(result) > 200:
            result = f"Use this tool to answer questions about: {user_description}. Only use it for uploaded content."

        return result

    except Exception as e:
        print(f"Warning: LLM description enhancement failed ({e}). Using original description.")
        return f"Use this tool to answer questions about: {user_description}. Only use it for uploaded content."