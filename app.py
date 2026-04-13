"""
app.py — Streamlit Chat UI (Phase 6).

ChatGPT-style streaming interface with:
  - Expandable source citations
  - Sidebar with index stats, document uploader, and re-index button
  - Toggle between Agent mode (with web search) and RAG-only mode

Usage:
    streamlit run app.py
"""

import os
import sys
import shutil
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent))

load_dotenv()

from ingestion import (
    get_or_build_vector_store,
    get_index_stats,
    DOCS_DIR,
    CHROMA_DIR,
    SUPPORTED_EXTENSIONS,
)
from agent import (
    get_rag_chain,
    get_agent_executor,
    format_sources,
)


# ── Page Config ──────────────────────────────────────────────

st.set_page_config(
    page_title="Dev-Onboarding Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Custom Styles ────────────────────────────────────────────

st.markdown("""
<style>
    /* Main container */
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #0f0f1a 100%);
        border-right: 1px solid rgba(99, 102, 241, 0.2);
    }

    /* Chat messages */
    .stChatMessage {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(99, 102, 241, 0.1);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.5rem;
    }

    /* Stats cards */
    .stat-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.15), rgba(139, 92, 246, 0.1));
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.75rem;
        text-align: center;
    }
    .stat-card h3 {
        color: #a5b4fc;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin: 0;
    }
    .stat-card p {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0.25rem 0 0 0;
    }

    /* Source citation expanders */
    .streamlit-expanderHeader {
        background: rgba(99, 102, 241, 0.1);
        border-radius: 8px;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
        transform: translateY(-1px);
    }

    /* Header */
    .main-header {
        text-align: center;
        padding: 1rem 0 2rem 0;
    }
    .main-header h1 {
        background: linear-gradient(135deg, #6366f1, #8b5cf6, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2rem;
        font-weight: 800;
    }
    .main-header p {
        color: #94a3b8;
        font-size: 1rem;
    }

    /* Mode toggle */
    .mode-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .mode-agent {
        background: rgba(16, 185, 129, 0.2);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .mode-rag {
        background: rgba(99, 102, 241, 0.2);
        color: #a5b4fc;
        border: 1px solid rgba(99, 102, 241, 0.3);
    }
</style>
""", unsafe_allow_html=True)


# ── Session State Initialization ─────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store_loaded" not in st.session_state:
    st.session_state.vector_store_loaded = False


# ── Helper Functions ─────────────────────────────────────────

@st.cache_resource
def init_vector_store():
    """Load or build the vector store (cached across reruns)."""
    return get_or_build_vector_store()


def rebuild_index():
    """Force rebuild the vector store."""
    st.cache_resource.clear()
    get_or_build_vector_store(force_rebuild=True)
    st.session_state.vector_store_loaded = True


# ── API Key Check ────────────────────────────────────────────

if not os.getenv("OPENAI_API_KEY"):
    st.error("⚠️ **OPENAI_API_KEY not set.** Copy `.env.example` to `.env` and add your API key, then restart.")
    st.code("cp .env.example .env\n# Edit .env and set OPENAI_API_KEY=sk-...", language="bash")
    st.stop()


# ── Initialize Vector Store ─────────────────────────────────

with st.spinner("🔄 Loading index..."):
    init_vector_store()
    st.session_state.vector_store_loaded = True


# ── Sidebar ──────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Settings")

    # Mode toggle
    agent_mode = st.toggle(
        "🌐 Agent Mode (Web Search)",
        value=False,
        help="Enable to let the AI search the web for external library docs. Disable for faster RAG-only mode.",
    )

    has_tavily = bool(os.getenv("TAVILY_API_KEY"))
    if agent_mode and not has_tavily:
        st.warning("⚠️ TAVILY_API_KEY not set. Web search won't be available.")

    if agent_mode:
        st.markdown('<span class="mode-badge mode-agent">🌐 AGENT MODE</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="mode-badge mode-rag">📚 RAG-ONLY MODE</span>', unsafe_allow_html=True)

    st.markdown("---")

    # Index stats
    st.markdown("## 📊 Index Stats")
    stats = get_index_stats()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <h3>Chunks</h3>
            <p>{stats['chunk_count']}</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <h3>Files</h3>
            <p>{len(stats['files'])}</p>
        </div>
        """, unsafe_allow_html=True)

    if stats["files"]:
        with st.expander("📁 Indexed Files", expanded=False):
            for f in stats["files"]:
                st.markdown(f"- `{f}`")

    st.markdown("---")

    # Document uploader
    st.markdown("## 📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "Drop files here",
        accept_multiple_files=True,
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        help="Supported: .md, .py, .js, .pdf, .txt",
    )

    if uploaded_files:
        if st.button("📥 Upload & Re-index", use_container_width=True):
            DOCS_DIR.mkdir(parents=True, exist_ok=True)
            for uf in uploaded_files:
                dest = DOCS_DIR / uf.name
                dest.write_bytes(uf.read())
                st.toast(f"✓ Saved {uf.name}")

            with st.spinner("Re-indexing..."):
                rebuild_index()
            st.success("✓ Index rebuilt!")
            st.rerun()

    st.markdown("---")

    # Rebuild button
    if st.button("🔄 Rebuild Index", use_container_width=True):
        with st.spinner("Rebuilding index from scratch..."):
            rebuild_index()
        st.success("✓ Index rebuilt!")
        st.rerun()

    # Clear chat
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Main Chat Area ───────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🤖 Dev-Onboarding Assistant</h1>
    <p>Ask questions about your codebase and documentation</p>
</div>
""", unsafe_allow_html=True)

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show sources if available
        if msg.get("sources"):
            with st.expander(f"📎 Sources ({len(msg['sources'])})", expanded=False):
                for src in msg["sources"]:
                    st.markdown(f"**{src['label']}**")
                    st.code(src["content"], language=src.get("file_type", "text"))
                    st.markdown("---")


# ── Chat Input ───────────────────────────────────────────────

if prompt := st.chat_input("Ask about your codebase..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                sources = []

                if agent_mode:
                    # Agent mode: use tool routing
                    executor = get_agent_executor()
                    result = executor.invoke({
                        "input": prompt,
                        "chat_history": [],
                    })
                    answer = result.get("output", "No answer generated.")

                    # Extract sources from intermediate steps
                    for step in result.get("intermediate_steps", []):
                        action, observation = step
                        if action.tool == "rag_search" and observation:
                            # Parse the formatted source blocks
                            source_blocks = observation.split("\n\n---\n\n")
                            for block in source_blocks:
                                if block.startswith("[Source"):
                                    lines = block.split("\n", 1)
                                    label = lines[0].strip("[]").split(": ", 1)[-1].rstrip("]")
                                    content = lines[1] if len(lines) > 1 else ""
                                    sources.append({
                                        "label": label,
                                        "content": content[:500],
                                        "file_type": "text",
                                    })

                else:
                    # RAG-only mode: direct chain
                    chain = get_rag_chain()
                    result = chain.invoke({"query": prompt})
                    answer = result.get("result", "No answer generated.")

                    # Format source citations
                    source_docs = result.get("source_documents", [])
                    if source_docs:
                        sources = format_sources(source_docs)

                st.markdown(answer)

                # Show sources
                if sources:
                    with st.expander(f"📎 Sources ({len(sources)})", expanded=False):
                        for src in sources:
                            st.markdown(f"**{src['label']}**")
                            st.code(src["content"], language=src.get("file_type", "text"))
                            st.markdown("---")

                # Save to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                })
