"""
agent.py — RAG chain, tool definitions, and LangChain agent with routing.

Provides two modes:
  1. RAG-only: Direct retrieval + generation (faster, no web search)
  2. Agent mode: GPT-4o decides between rag_search and web_search tools

Exports:
  - get_rag_chain()       → RAG-only chain for direct Q&A
  - get_agent_executor()  → Full agent with tool routing
  - format_sources()      → Helper to format source citations
"""

import os
from typing import Optional

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.documents import Document
from langchain_core.tools import Tool
from langchain_openai import ChatOpenAI

from ingestion import get_or_build_vector_store, load_vector_store, CHROMA_DIR

load_dotenv()

# ── LLM Configuration ───────────────────────────────────────

LLM_MODEL = "gpt-4o"
LLM_TEMPERATURE = 0


def get_llm(streaming: bool = False) -> ChatOpenAI:
    """Return the shared ChatOpenAI instance."""
    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        streaming=streaming,
    )


# ── RAG Prompt ───────────────────────────────────────────────

RAG_SYSTEM_PROMPT = """\
You are the Dev-Onboarding Assistant, an AI that helps developers understand \
internal codebases and documentation.

RULES:
1. Answer questions using ONLY the provided context documents.
2. If the context doesn't contain enough information, say so clearly — \
do NOT hallucinate or make up answers.
3. Always cite your sources by mentioning the file name and relevant section.
4. When showing code, preserve the original formatting and add brief explanations.
5. Be concise but thorough. Developers prefer direct answers over verbose prose.
6. If a question spans multiple topics, address each part with its own source citation.

CONTEXT:
{context}
"""

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", RAG_SYSTEM_PROMPT),
    ("human", "{input}"),
])

# ── Agent Prompt ─────────────────────────────────────────────

AGENT_SYSTEM_PROMPT = """\
You are the Dev-Onboarding Assistant, an AI that helps developers understand \
internal codebases, documentation, and external libraries.

You have access to tools. Choose the right tool based on the question:
- Use `rag_search` for questions about the internal codebase, architecture, \
app setup, or custom code (DocTypes, controllers, hooks, etc.)
- Use `web_search` for questions about external libraries, Python/JS features, \
general programming concepts, or anything not in the internal docs.

When answering:
1. Always cite your sources (file names for internal docs, URLs for web results).
2. Be concise but thorough.
3. If a question needs both internal and external context, use both tools.
"""

AGENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", AGENT_SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])


# ── Retriever ────────────────────────────────────────────────

def get_retriever(search_type: str = "mmr", k: int = 5):
    """
    Get a retriever from the vector store.
    Uses MMR (Maximal Marginal Relevance) for diverse results.
    """
    vs = load_vector_store(CHROMA_DIR)
    return vs.as_retriever(
        search_type=search_type,
        search_kwargs={"k": k},
    )


# ── RAG-Only Chain (LCEL) ───────────────────────────────────

def _format_docs(docs: list[Document]) -> str:
    """Format retrieved documents into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def get_rag_chain(streaming: bool = False):
    """
    Build a retrieval → prompt → LLM chain using LCEL.
    Returns a callable that accepts {"query": "..."} and returns
    {"result": "...", "source_documents": [...]}.
    """
    retriever = get_retriever()
    llm = get_llm(streaming=streaming)

    # LCEL chain: retrieve docs → format into prompt → LLM → parse
    _chain = (
        {
            "context": retriever | _format_docs,
            "input": RunnablePassthrough(),
        }
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    # Wrap to match the old RetrievalQA interface (returns result + source_documents)
    class _RAGChain:
        def invoke(self, inputs):
            query = inputs.get("query", "")
            # Retrieve documents separately so we can return them
            source_docs = retriever.invoke(query)
            # Run the chain
            answer = _chain.invoke(query)
            return {"result": answer, "source_documents": source_docs}

    return _RAGChain()


# ── Tool Definitions ─────────────────────────────────────────

def _rag_search(query: str) -> str:
    """Search the indexed codebase and documentation."""
    retriever = get_retriever()
    docs = retriever.invoke(query)

    if not docs:
        return "No relevant documents found in the codebase index."

    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        block = doc.metadata.get("block_name", "")
        block_info = f" → {block}" if block else ""
        results.append(
            f"[Source {i}: {source}{block_info}]\n{doc.page_content}"
        )

    return "\n\n---\n\n".join(results)


def _get_web_search_func():
    """
    Returns the web search function if Tavily API key is available.
    Returns None if not configured.
    """
    tavily_key = os.getenv("TAVILY_API_KEY")
    if not tavily_key:
        return None

    try:
        from langchain_community.tools.tavily_search import TavilySearchResults

        tavily_tool = TavilySearchResults(
            max_results=3,
            search_depth="basic",
        )

        def web_search(query: str) -> str:
            """Search the web for external documentation and libraries."""
            results = tavily_tool.invoke(query)
            if not results:
                return "No web results found."

            formatted = []
            for r in results:
                formatted.append(
                    f"[{r.get('url', 'No URL')}]\n{r.get('content', 'No content')}"
                )
            return "\n\n---\n\n".join(formatted)

        return web_search

    except ImportError:
        print("⚠  langchain-tavily not installed. Web search disabled.")
        return None


def get_tools() -> list[Tool]:
    """Build the list of tools available to the agent."""
    tools = [
        Tool(
            name="rag_search",
            description=(
                "Search the indexed internal codebase and documentation. "
                "Use this for questions about: Frappe DocTypes, app setup, "
                "custom controllers, hooks, database queries, internal APIs, "
                "and any project-specific code or architecture."
            ),
            func=_rag_search,
        ),
    ]

    web_search_func = _get_web_search_func()
    if web_search_func:
        tools.append(
            Tool(
                name="web_search",
                description=(
                    "Search the live web for external documentation. "
                    "Use this for questions about: Python/JavaScript standard libraries, "
                    "third-party packages (e.g., pandas, React), general programming "
                    "concepts, or anything NOT specific to the internal codebase."
                ),
                func=web_search_func,
            )
        )

    return tools


# ── Agent Executor (custom, Python 3.14 compatible) ──────────

def get_agent_executor(streaming: bool = False):
    """
    Build a tool-calling agent that routes between rag_search and web_search.

    Uses llm.bind_tools() + manual tool dispatch instead of the legacy
    AgentExecutor (which is broken on Python 3.14 due to Pydantic issues).
    """
    llm = get_llm(streaming=streaming)
    tools = get_tools()

    # Build a tool lookup for dispatch
    tool_map = {tool.name: tool for tool in tools}

    # Bind tool schemas to the LLM so it can generate tool calls
    llm_with_tools = llm.bind_tools(tools)

    class _AgentExecutor:
        """Minimal agent executor that loops until the LLM stops calling tools."""

        def invoke(self, inputs):
            query = inputs.get("input", "")
            chat_history = inputs.get("chat_history", [])

            messages = [
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            ]
            for msg in chat_history:
                messages.append(msg)
            messages.append({"role": "user", "content": query})

            intermediate_steps = []
            max_iterations = 5

            for _ in range(max_iterations):
                response = llm_with_tools.invoke(messages)

                # If no tool calls, we're done
                if not response.tool_calls:
                    return {
                        "output": response.content,
                        "intermediate_steps": intermediate_steps,
                    }

                # Process each tool call
                messages.append(response)
                for tool_call in response.tool_calls:
                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]
                    tool_id = tool_call.get("id", "")

                    func = tool_map.get(tool_name)
                    if func:
                        observation = func.invoke(tool_args.get("query", tool_args.get("__arg1", str(tool_args))))
                    else:
                        observation = f"Tool '{tool_name}' not found."

                    # Record for source extraction
                    class _Action:
                        def __init__(self, t):
                            self.tool = t
                    intermediate_steps.append((_Action(tool_name), observation))

                    # Add tool response to messages
                    from langchain_core.messages import ToolMessage
                    messages.append(ToolMessage(content=observation, tool_call_id=tool_id))

            # Fallback if max iterations reached
            return {
                "output": "I reached the maximum number of tool calls. Here's what I found so far based on the tools I used.",
                "intermediate_steps": intermediate_steps,
            }

    return _AgentExecutor()


# ── Source Formatting ────────────────────────────────────────

def format_sources(source_documents: list[Document]) -> list[dict]:
    """
    Format source documents into a list of citation dicts
    for display in the UI.
    """
    sources = []
    seen = set()

    for doc in source_documents:
        source = doc.metadata.get("source", "unknown")
        block_name = doc.metadata.get("block_name", "")
        block_type = doc.metadata.get("block_type", "")
        lines = doc.metadata.get("lines", "")
        file_type = doc.metadata.get("file_type", "")

        # Deduplicate by source + block
        key = f"{source}:{block_name}:{lines}"
        if key in seen:
            continue
        seen.add(key)

        label = source
        if block_name and block_name != "__module__":
            label += f" → {block_type} {block_name}"
        if lines:
            label += f" (lines {lines})"

        sources.append({
            "label": label,
            "source": source,
            "block_name": block_name,
            "file_type": file_type,
            "content": doc.page_content[:500],  # truncate for display
        })

    return sources
