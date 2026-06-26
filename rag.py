# ==========================================================
# RAG Module
# Task 6: Retrieval-Augmented Generation (RAG)
# ==========================================================

import os
import warnings
import logging

# Suppress all warnings and telemetry messages
warnings.filterwarnings("ignore")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TQDM_DISABLE"] = "1"

# Configure logger for Hugging Face to only show critical errors
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from rich.console import Console
from rich.panel import Panel

console = Console()

# ----------------------------------------------------------
# Folder Paths
# ----------------------------------------------------------

DOCUMENTS_PATH = "documents"
VECTOR_DB_PATH = "database/vector_db"

# ----------------------------------------------------------
# Embedding Model
# ----------------------------------------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Global vector store cache (Singleton pattern)
_vector_store = None

# ----------------------------------------------------------
# Load Documents
# ----------------------------------------------------------

def load_documents():
    with console.status("[bold cyan]Loading Company Documents..."):
        loader = DirectoryLoader(
            DOCUMENTS_PATH,
            glob="*.txt",
            loader_cls=TextLoader
        )
        documents = loader.load()
    console.print(f"[green]* {len(documents)} documents loaded successfully.[/green]")
    return documents

# ----------------------------------------------------------
# Split Documents
# ----------------------------------------------------------

def split_documents(documents):
    with console.status("[bold cyan]Splitting Documents..."):
        # Pre-split documents by their section headers to keep topics isolated
        isolated_docs = []
        for doc in documents:
            if "============================================================" in doc.page_content:
                sections = doc.page_content.split("============================================================")
                for section in sections:
                    section_content = section.strip()
                    if section_content:
                        isolated_docs.append(
                            Document(
                                page_content=section_content,
                                metadata=doc.metadata.copy()
                            )
                        )
            else:
                isolated_docs.append(doc)

        # Splitting using paragraph boundary and whitespace separators
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=50,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(isolated_docs)
    console.print(f"[green]* {len(chunks)} chunks created.[/green]")
    return chunks

# ----------------------------------------------------------
# Create Vector Database
# ----------------------------------------------------------

def create_vector_store(chunks):
    with console.status("[bold cyan]Creating Vector Database..."):
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=VECTOR_DB_PATH
        )
    console.print("[green]* Vector database created successfully.[/green]")
    return vector_store

# ----------------------------------------------------------
# Load or Initialize Vector Store
# ----------------------------------------------------------

def get_or_create_vector_store():
    global _vector_store
    if _vector_store is not None:
        return _vector_store

    # Check if Vector DB directory already exists and contains data
    if os.path.exists(VECTOR_DB_PATH) and os.listdir(VECTOR_DB_PATH):
        with console.status("[bold green]Loading Vector Database..."):
            _vector_store = Chroma(
                persist_directory=VECTOR_DB_PATH,
                embedding_function=embedding_model
            )
        console.print("[green]* Vector Database loaded from disk.[/green]")
    else:
        docs = load_documents()
        chunks = split_documents(docs)
        _vector_store = create_vector_store(chunks)

    return _vector_store

# ----------------------------------------------------------
# Retrieve Context
# ----------------------------------------------------------

def retrieve_context(query):
    vector_store = get_or_create_vector_store()

    # Utilize MMR (Maximal Marginal Relevance) to retrieve diverse & non-overlapping chunks
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3, "fetch_k": 5}
    )

    documents = retriever.invoke(query)

    # Sort retrieved contexts: Policies/Manuals first, FAQs second
    policy_contents = []
    faq_contents = []
    seen = set()

    for doc in documents:
        content = doc.page_content.strip()
        if content in seen:
            continue
        seen.add(content)

        source = doc.metadata.get("source", "").lower()
        if "faq" in source:
            faq_contents.append(content)
        else:
            policy_contents.append(content)

    # Combine: Policies at the top, FAQs at the bottom
    ordered_contents = policy_contents + faq_contents
    context = "\n\n".join(ordered_contents)
    return context

# ----------------------------------------------------------
# Test RAG
# ----------------------------------------------------------

if __name__ == "__main__":
    # Initialize / load vector store
    get_or_create_vector_store()

    console.print(
        Panel.fit(
            "RAG Pipeline Initialized Successfully",
            title="Success",
            border_style="green"
        )
    )

    while True:
        query = input("\nEnter Query (type 'exit' to quit): ")
        if query.lower() == "exit":
            break

        context = retrieve_context(query)

        console.print(
            Panel(
                context,
                title="Retrieved Context",
                border_style="cyan"
            )
        )