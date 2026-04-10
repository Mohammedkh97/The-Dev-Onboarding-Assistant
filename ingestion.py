"""
ingestion.py — Document loading, chunking, and embedding pipeline.

Walks the sample_docs/ directory, applies type-aware chunking strategies,
embeds with OpenAI text-embedding-3-small, and persists to local ChromaDB.

Usage:
    python ingestion.py              # Build index (skip if already exists)
    python ingestion.py --rebuild    # Force rebuild from scratch
"""

import ast
import os
import sys
import shutil
import textwrap
from pathlib import Path

from dotenv import load_dotenv
from langchain.text_splitter import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
    Language,
)
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

# ── Configuration ────────────────────────────────────────────

load_dotenv()

DOCS_DIR = Path(__file__).parent / "sample_docs"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "dev_onboarding"

CHUNK_SIZE = 800       # target tokens (approx chars / 4)
CHUNK_OVERLAP = 200    # overlap in characters

EMBEDDING_MODEL = "text-embedding-3-small"


# ── Embedding model (singleton) ─────────────────────────────

def get_embeddings():
    """Return the shared OpenAI embedding model instance."""
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


# ── Document loaders ────────────────────────────────────────

def load_markdown(file_path: Path) -> list[Document]:
    """
    Split Markdown on heading boundaries so each chunk covers one concept.
    Falls back to recursive splitting for sections that are still too large.
    """
    raw_text = file_path.read_text(encoding="utf-8")

    # Split on ## and ### headings
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("##", "Section"),
            ("###", "Subsection"),
        ],
        strip_headers=False,
    )
    header_docs = header_splitter.split_text(raw_text)

    # Further split any chunks that are too large
    secondary_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    docs = []
    for doc in header_docs:
        if len(doc.page_content) > CHUNK_SIZE:
            sub_docs = secondary_splitter.split_documents([doc])
            docs.extend(sub_docs)
        else:
            docs.append(doc)

    # Attach file metadata
    for doc in docs:
        doc.metadata["source"] = str(file_path.relative_to(Path(__file__).parent))
        doc.metadata["file_type"] = "markdown"

    return docs


def _extract_python_blocks(source: str) -> list[dict]:
    """
    Use the AST to extract top-level functions and classes
    with their line ranges. Returns a list of dicts with
    'name', 'type', 'start_line', 'end_line', 'source'.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    lines = source.splitlines(keepends=True)
    blocks = []

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = node.lineno - 1
            end = node.end_lineno
            block_source = "".join(lines[start:end])
            blocks.append({
                "name": node.name,
                "type": "class" if isinstance(node, ast.ClassDef) else "function",
                "start_line": node.lineno,
                "end_line": end,
                "source": block_source,
            })

    return blocks


def load_python(file_path: Path) -> list[Document]:
    """
    Split Python files on AST-detected function/class boundaries
    so methods and functions are never cut mid-body.
    """
    raw_text = file_path.read_text(encoding="utf-8")
    blocks = _extract_python_blocks(raw_text)
    relative_path = str(file_path.relative_to(Path(__file__).parent))

    if not blocks:
        # Fallback: treat as plain text
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        docs = splitter.create_documents(
            [raw_text],
            metadatas=[{
                "source": relative_path,
                "file_type": "python",
            }],
        )
        return docs

    # Also capture the module-level docstring / imports
    first_block_start = blocks[0]["start_line"] - 1
    if first_block_start > 0:
        lines = raw_text.splitlines(keepends=True)
        preamble = "".join(lines[:first_block_start]).strip()
        if preamble:
            blocks.insert(0, {
                "name": "__module__",
                "type": "preamble",
                "start_line": 1,
                "end_line": first_block_start,
                "source": preamble,
            })

    # Secondary splitter for oversized blocks
    secondary_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    docs = []
    for block in blocks:
        metadata = {
            "source": relative_path,
            "file_type": "python",
            "block_name": block["name"],
            "block_type": block["type"],
            "lines": f"{block['start_line']}-{block['end_line']}",
        }

        if len(block["source"]) > CHUNK_SIZE:
            sub_docs = secondary_splitter.create_documents(
                [block["source"]],
                metadatas=[metadata],
            )
            docs.extend(sub_docs)
        else:
            docs.append(Document(page_content=block["source"], metadata=metadata))

    return docs


def load_javascript(file_path: Path) -> list[Document]:
    """
    Language-aware recursive splitting for JavaScript files
    that respects function and block boundaries.
    """
    raw_text = file_path.read_text(encoding="utf-8")
    relative_path = str(file_path.relative_to(Path(__file__).parent))

    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.JS,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    docs = splitter.create_documents(
        [raw_text],
        metadatas=[{
            "source": relative_path,
            "file_type": "javascript",
        }],
    )
    return docs


def load_pdf(file_path: Path) -> list[Document]:
    """
    Load PDF pages and split into paragraph-based chunks.
    """
    loader = PyPDFLoader(str(file_path))
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    docs = splitter.split_documents(pages)

    relative_path = str(file_path.relative_to(Path(__file__).parent))
    for doc in docs:
        doc.metadata["source"] = relative_path
        doc.metadata["file_type"] = "pdf"

    return docs


def load_text(file_path: Path) -> list[Document]:
    """
    Paragraph-first recursive splitting for plain text files.
    """
    raw_text = file_path.read_text(encoding="utf-8")
    relative_path = str(file_path.relative_to(Path(__file__).parent))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    docs = splitter.create_documents(
        [raw_text],
        metadatas=[{
            "source": relative_path,
            "file_type": "text",
        }],
    )
    return docs


# ── Dispatch by file extension ──────────────────────────────

LOADERS = {
    ".md": load_markdown,
    ".py": load_python,
    ".js": load_javascript,
    ".pdf": load_pdf,
    ".txt": load_text,
}

SUPPORTED_EXTENSIONS = set(LOADERS.keys())


def load_all_documents(docs_dir: Path = DOCS_DIR) -> list[Document]:
    """
    Walk the documents directory and load all supported files
    using the appropriate type-aware strategy.
    """
    all_docs = []
    files_loaded = 0

    for root, _, files in os.walk(docs_dir):
        for fname in sorted(files):
            fpath = Path(root) / fname
            ext = fpath.suffix.lower()

            if ext not in SUPPORTED_EXTENSIONS:
                print(f"  [SKIP] Skipping unsupported file: {fpath.name}")
                continue

            loader = LOADERS[ext]
            try:
                docs = loader(fpath)
                all_docs.extend(docs)
                files_loaded += 1
                print(f"  [OK] {fpath.name} -> {len(docs)} chunks")
            except Exception as e:
                print(f"  [ERR] Error loading {fpath.name}: {e}")

    print(f"\n  Loaded {files_loaded} files -> {len(all_docs)} total chunks")
    return all_docs


# ── Vector store operations ─────────────────────────────────

def build_vector_store(
    documents: list[Document],
    persist_dir: Path = CHROMA_DIR,
) -> Chroma:
    """
    Embed documents and store in a persistent ChromaDB collection.
    """
    print(f"\n[*] Embedding {len(documents)} chunks with {EMBEDDING_MODEL}...")

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=get_embeddings(),
        persist_directory=str(persist_dir),
        collection_name=COLLECTION_NAME,
    )

    print(f"[OK] Vector store created at {persist_dir}")
    return vector_store


def load_vector_store(persist_dir: Path = CHROMA_DIR) -> Chroma:
    """
    Load an existing ChromaDB collection from disk.
    """
    vector_store = Chroma(
        persist_directory=str(persist_dir),
        embedding_function=get_embeddings(),
        collection_name=COLLECTION_NAME,
    )
    return vector_store


def get_or_build_vector_store(
    docs_dir: Path = DOCS_DIR,
    persist_dir: Path = CHROMA_DIR,
    force_rebuild: bool = False,
) -> Chroma:
    """
    Main entry point: load from disk if available, otherwise build fresh.
    Use force_rebuild=True to clear and re-index.
    """
    if force_rebuild and persist_dir.exists():
        print("[*] Clearing existing index...")
        # Use ChromaDB's API to delete the collection instead of
        # shutil.rmtree, which fails on Windows due to file locks.
        try:
            import chromadb
            client = chromadb.PersistentClient(path=str(persist_dir))
            try:
                client.delete_collection(COLLECTION_NAME)
            except ValueError:
                pass  # Collection didn't exist
            del client
        except Exception as e:
            print(f"[WARN] Could not clear via API ({e}), trying file delete...")
            try:
                shutil.rmtree(persist_dir)
            except PermissionError:
                print("[WARN] Files locked. Will overwrite collection instead.")

    if persist_dir.exists():
        # Check if the collection actually has data
        vs = load_vector_store(persist_dir)
        count = vs._collection.count()
        if count > 0 and not force_rebuild:
            print(f"[*] Loading existing vector store from disk...")
            print(f"[OK] Loaded {count} chunks from {persist_dir}")
            return vs

    print("[*] Loading and indexing documents...")
    documents = load_all_documents(docs_dir)
    if not documents:
        print("[WARN] No documents found. Add files to sample_docs/ and try again.")
        sys.exit(1)

    return build_vector_store(documents, persist_dir)


def get_index_stats(persist_dir: Path = CHROMA_DIR) -> dict:
    """Return stats about the current index (for the UI sidebar)."""
    if not persist_dir.exists():
        return {"exists": False, "chunk_count": 0, "files": []}

    vs = load_vector_store(persist_dir)
    collection = vs._collection
    count = collection.count()

    # Get unique source files
    if count > 0:
        results = collection.get(include=["metadatas"])
        sources = list({
            m.get("source", "unknown")
            for m in results["metadatas"]
        })
    else:
        sources = []

    return {
        "exists": True,
        "chunk_count": count,
        "files": sorted(sources),
    }


# ── CLI entry point ─────────────────────────────────────────

if __name__ == "__main__":
    rebuild = "--rebuild" in sys.argv

    print("=" * 50)
    print("  Dev-Onboarding Assistant — Ingestion Pipeline")
    print("=" * 50)

    if not os.getenv("OPENAI_API_KEY"):
        print("\n[ERR] OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")
        sys.exit(1)

    vs = get_or_build_vector_store(force_rebuild=rebuild)

    stats = get_index_stats()
    print(f"\n[*] Index stats:")
    print(f"   Chunks: {stats['chunk_count']}")
    print(f"   Files:  {len(stats['files'])}")
    for f in stats["files"]:
        print(f"     - {f}")

    print("\n[OK] Done! Ready for queries.")
