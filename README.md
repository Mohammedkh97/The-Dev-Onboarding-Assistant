# Dev-Onboarding Assistant — RAG Agent

A conversational AI agent that helps developers navigate complex codebases and documentation. Ask natural language questions and get grounded answers with source citations.

## The Problem: 
- When a new developer joins a team, they spend days reading through fragmented Notion pages, Slack threads, and custom app logic just to understand the system architecture.
## The Solution: 
- A RAG Agent that ingests a company's technical documentation and code repositories (perfect for parsing custom Frappe apps or ERPNext logic). A new hire can ask it things like:

1. "How do I set up the local Postgres database?"
2. "Where is the authentication logic handled in the custom application?"
3. "What API do we use for sending emails?"

---

## What This Is

This is a **Retrieval-Augmented Generation (RAG) agent** built with:

| Component | Technology |
|---|---|
| Orchestration | LangChain |
| LLM | GPT-4o |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector Database | ChromaDB (local, no server needed) |
| Web Search | Tavily API (optional) |
| UI | Streamlit |

You point it at a folder of documents — Markdown files, Python/JS source code, PDFs — and it indexes them. Developers can then ask questions in plain English and get precise, cited answers drawn directly from those documents.

---

## Prerequisites

- Python 3.10+
- An OpenAI API key
- A Tavily API key (optional — enables web search for questions about external libraries)

That's it. No databases, no servers, no Frappe, no ERPNext.

---

## Setup

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd rag_agent

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your API keys
cp .env.example .env
# Open .env and set OPENAI_API_KEY (and optionally TAVILY_API_KEY)

# 4. Add your documents to the sample_docs/ folder
# Supported: .md  .py  .js  .pdf  .txt

# 5. Launch
streamlit run app.py
```

On first launch the agent automatically ingests, chunks, and embeds your documents. Subsequent launches load from disk instantly with no re-embedding cost.

---

## Project Structure

```
rag_agent/
├── app.py              # Streamlit chat UI (Phase 6)
├── agent.py            # RAG chain + LangChain agent with routing (Phases 4–5)
├── ingestion.py        # Document loading, chunking, embedding (Phases 2–3)
├── rag_agent.py        # Phase 1: original terminal REPL (still works)
├── requirements.txt
├── .env.example
└── sample_docs/        # Put your documents here
    ├── frappe_doctypes.md
    ├── frappe_app_setup.md
    ├── sales_invoice.py
    └── onboarding_form.js
```

---

## How It Works

### Ingestion (`ingestion.py`)

Documents in `sample_docs/` are loaded and split using a type-aware chunking strategy:

- **Markdown** — split on heading boundaries (`##`, `###`) so each chunk covers one concept
- **Python** — split on AST-detected function/class boundaries so methods are never cut in half
- **JavaScript** — language-aware recursive splitting that respects function blocks
- **PDF / Text** — paragraph-first recursive splitting

Each chunk is embedded with `text-embedding-3-small` and stored in a local ChromaDB collection.

### Retrieval & Generation (`agent.py`)

When a developer asks a question:

1. The question is embedded using the same model
2. ChromaDB returns the 5 most relevant (and diverse) chunks via MMR search
3. Those chunks are injected into a prompt alongside the question
4. GPT-4o generates an answer grounded only in that context

### Agent Routing (`agent.py`)

The agent has two tools:

- **`rag_search`** — searches your indexed documents (for codebase/architecture questions)
- **`web_search`** — searches the live web via Tavily (for external libraries, general Python, etc.)

GPT-4o reads the tool descriptions and decides which to invoke. No hard-coded routing rules.

### UI (`app.py`)

- ChatGPT-style streaming interface
- Expandable source citations showing which file and function each answer came from
- Sidebar with index stats, document uploader, and one-click re-index
- Toggle between Agent mode (with web search) and RAG-only mode (faster)

---

## Adding Your Own Documents

Drop files into `sample_docs/` (or any subdirectory), then either:

- Click **Rebuild Index** in the sidebar, or
- Run `python ingestion.py --rebuild` from the terminal

---

## Terminal Mode (Phase 1)

If you want a quick terminal interface without Streamlit:

```bash
python rag_agent.py
```

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | ✅ Yes | Used for GPT-4o and embeddings |
| `TAVILY_API_KEY` | Optional | Enables web search tool. Get a free key at tavily.com |