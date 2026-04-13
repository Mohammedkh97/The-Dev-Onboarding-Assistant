"""
rag_agent.py — Terminal REPL interface (Phase 1).

A simple command-line Q&A loop that uses the RAG chain
to answer developer questions with source citations.

Usage:
    python rag_agent.py
"""

import os
import sys
import textwrap

from dotenv import load_dotenv

load_dotenv()


def main():
    """Run the terminal REPL."""

    print()
    print("=" * 56)
    print("  Dev-Onboarding Assistant -- Terminal Mode")
    print("=" * 56)
    print()

    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("[ERR] OPENAI_API_KEY not set.")
        print("  Copy .env.example to .env and add your API key.")
        sys.exit(1)

    # Build / load the vector store
    print("Loading index...")
    from ingestion import get_or_build_vector_store
    get_or_build_vector_store()

    # Build the RAG chain
    print("Initializing RAG chain...\n")
    from agent import get_rag_chain, format_sources
    chain = get_rag_chain()

    print("Ready! Ask questions about your codebase.")
    print("Type 'quit' or 'exit' to stop.\n")
    print("-" * 56)

    while True:
        try:
            question = input("\n[?] You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() in ("quit", "exit", "q"):
            print("\nGoodbye!")
            break

        try:
            result = chain.invoke({"query": question})

            answer = result.get("result", "No answer generated.")
            source_docs = result.get("source_documents", [])

            # Print the answer
            print(f"\n[>] Assistant:\n")
            # Wrap long lines for readability
            for line in answer.split("\n"):
                if line.strip():
                    wrapped = textwrap.fill(line, width=80, subsequent_indent="   ")
                    print(f"   {wrapped}")
                else:
                    print()

            # Print source citations
            if source_docs:
                sources = format_sources(source_docs)
                print(f"\n   Sources ({len(sources)}):")
                for src in sources:
                    print(f"      - {src['label']}")

            print("\n" + "-" * 56)

        except Exception as e:
            print(f"\n   [ERR] Error: {e}")
            print("-" * 56)


if __name__ == "__main__":
    main()
