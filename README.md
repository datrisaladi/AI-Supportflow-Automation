<div align="center">

# AI SupportFlow Automation

**A multi-agent customer support helpdesk built with LangGraph. It classifies each query, routes it to a department agent, answers from a company knowledge base with RAG, asks a human to approve sensitive actions, and saves every conversation in SQLite.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://github.com/datrisaladi/AI-Supportflow-Automation)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C?logo=langchain&logoColor=white)](https://github.com/datrisaladi/AI-Supportflow-Automation)
[![Ollama](https://img.shields.io/badge/Ollama-qwen2.5%3A3b-000000?logo=ollama&logoColor=white)](https://github.com/datrisaladi/AI-Supportflow-Automation)
[![Chroma](https://img.shields.io/badge/ChromaDB-vector%20store-FF6F61)](https://github.com/datrisaladi/AI-Supportflow-Automation)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-all--MiniLM--L6--v2-FFD21E?logo=huggingface&logoColor=black)](https://github.com/datrisaladi/AI-Supportflow-Automation)
[![SQLite](https://img.shields.io/badge/SQLite-memory-003B57?logo=sqlite&logoColor=white)](https://github.com/datrisaladi/AI-Supportflow-Automation)

</div>

---

## Overview

SupportFlow is an automated helpdesk for **ABC Technologies**, a fictional SaaS company. Customer queries arrive through a command-line interface, and a LangGraph `StateGraph` handles each one in five steps:

1. **Classify** the query as *Sales*, *Technical*, *Billing*, *Account* or *Memory* using a local Qwen 2.5 model.
2. **Retrieve** the relevant policy, pricing, FAQ or troubleshooting text from a Chroma vector store built from the company documents.
3. **Draft** a reply with the matching department agent, using only the retrieved text.
4. **Ask a human to approve** sensitive requests (refunds, cancellations, account closures, escalations) before the reply is finalised.
5. **Polish** the reply with a QA supervisor agent, then **save** the exchange to SQLite so the customer's history can be recalled later.

Everything runs locally: the LLM through Ollama, embeddings through Hugging Face `sentence-transformers`, and storage in Chroma and SQLite.

## Features

- **Intent classification and routing**: the LLM labels each query, and conditional edges send it to `sales_agent`, `technical_agent`, `billing_agent` or `account_agent`.
- **Retrieval-augmented answers (RAG)**
  - Text documents are split at their section dividers, then chunked with `RecursiveCharacterTextSplitter` (600 characters, 50 overlap).
  - Chunks are embedded with `all-MiniLM-L6-v2` and stored in Chroma at `database/vector_db/`.
  - Retrieval uses MMR (`k=3`, `fetch_k=5`), drops duplicate chunks, and lists policy and manual text before FAQ text.
  - The vector store is built on the first run and loaded from disk after that.
- **Answers limited to the knowledge base**: department prompts tell the model to use only the retrieved context and to say the information is unavailable when it isn't there.
- **Human approval**: keyword rules flag refunds, compensation, subscription cancellations, account closures and manager or supervisor escalations. The operator approves with `yes`; a `no` replaces the draft with a message saying the request has been escalated to a human supervisor.
- **QA supervisor agent**: a second LLM pass tidies grammar and formatting without changing the facts. Regex clean-up then removes stray greetings, signatures and leaked instructions, and the department's greeting and signature are added back.
- **Conversation memory**: every exchange is stored in `database/memory.db`. A *Memory* query (for example *"What was my previous support issue?"*) skips RAG and returns the customer's last 5 support queries.
- **Scripted test run**: `test_supportflow.py` seeds the database, answers approval prompts automatically, and runs 6 scenarios through the whole graph.

## Architecture

```mermaid
graph TD
    START --> intent_classification["Intent Classification"]

    intent_classification -- "intent == Memory" --> memory_recall_check["Memory Recall Check"]
    intent_classification -- "otherwise" --> department_routing["Department Routing"]
    department_routing --> memory_recall_check

    memory_recall_check -- "intent == Memory" --> memory_recall["Memory Recall Agent"]
    memory_recall_check -- "otherwise" --> rag_retrieval["RAG Retrieval (Chroma, MMR)"]

    rag_retrieval -- sales_agent --> sales_agent["Sales Agent"]
    rag_retrieval -- technical_agent --> technical_agent["Technical Agent"]
    rag_retrieval -- billing_agent --> billing_agent["Billing Agent"]
    rag_retrieval -- account_agent --> account_agent["Account Agent"]

    sales_agent --> human_approval["Human Approval Check"]
    technical_agent --> human_approval
    billing_agent --> human_approval
    account_agent --> human_approval

    human_approval --> supervisor_agent["QA Supervisor"]
    supervisor_agent --> save_conversation["Save to SQLite"]
    memory_recall --> save_conversation
    save_conversation --> END
```

A pre-rendered image of the workflow is also included:

<p align="center">
  <img src="Workflow_Diagram.png" width="85%" alt="SupportFlow LangGraph workflow" />
</p>

## Tech Stack

| Layer | Technology |
| --- | --- |
| Workflow orchestration | LangGraph `StateGraph` with conditional edges |
| LLM | `qwen2.5:3b` via Ollama (`langchain-ollama`, temperature 0) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (`langchain-huggingface`) |
| Vector store | Chroma (`langchain-chroma`, `chromadb`) |
| Document loading and chunking | `langchain-community` `DirectoryLoader` / `TextLoader`, `langchain-text-splitters` |
| Memory | SQLite (`sqlite3`) |
| Terminal UI | Rich |

## Project Structure

```text
AI-Supportflow-Automation/
├── main.py                 # LangGraph state, nodes, graph wiring and CLI loop
├── router.py               # LLM intent classifier and department routing table
├── rag.py                  # Document loading, chunking, Chroma store and MMR retriever
├── memory.py               # SQLite setup, saving and lookup helpers
├── config.py               # Shared ChatOllama model instance
├── test_supportflow.py     # Scripted end-to-end test run of 6 scenarios
├── documents/              # Knowledge base
│   ├── company_policy.txt
│   ├── faq.txt
│   ├── pricing_guide.txt
│   └── technical_manual.txt
├── database/
│   └── memory.db           # SQLite conversation store (vector_db/ is created at runtime)
├── Workflow_Diagram.png    # Rendered workflow graph
├── requirements.txt
├── .gitignore
└── README.md
```

### SQLite schema

`memory.initialize_database()` creates this table the first time the app runs:

```sql
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_name TEXT,
    customer_query TEXT,
    department TEXT,
    response TEXT
);
```

## Getting Started

### Prerequisites

- Python 3.10 or higher
- [Ollama](https://ollama.com/) installed and running, with the model pulled:

```bash
ollama pull qwen2.5:3b
```

- Internet access on the first run, to download the `all-MiniLM-L6-v2` embedding model from Hugging Face

### Installation

```bash
git clone https://github.com/datrisaladi/AI-Supportflow-Automation.git
cd AI-Supportflow-Automation

python -m venv venv
# Windows
.\venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Configuration

No API keys or environment variables are needed. To change settings, edit the code directly:

- **LLM model**: `config.py` → `ChatOllama(model="qwen2.5:3b")`
- **Knowledge base**: add or edit `.txt` files in `documents/`, then delete `database/vector_db/` so the index is rebuilt on the next run
- **Database path**: `memory.py` → `DATABASE_NAME`

Run every command from the project root, because the document and database paths are relative.

### Usage

**Interactive helpdesk:**

```bash
python main.py
```

Enter a customer name and then a query. Type `exit` at the name prompt to quit. Example queries:

```text
What are the pricing plans available for your software?
I forgot my account password.
My application crashes whenever I upload a file.
I need a refund for my annual subscription.      # triggers human approval
What was my previous support issue?              # memory recall
```

**Scripted test run** (approval prompts are answered `yes` automatically):

```bash
python test_supportflow.py
```

**Testing individual modules:**

```bash
python rag.py       # build or load the vector store and try retrieval interactively
python router.py    # try intent classification interactively
python memory.py    # create the SQLite database
```

## Roadmap

- [ ] Generate the department greetings from the query instead of using fixed text
- [ ] Add timestamps to stored conversations
- [ ] Add a web front end and a REST API
- [ ] Allow model and path settings through environment variables
- [ ] Add support for PDF documents in the knowledge base

## Contributing

Contributions are welcome.

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push the branch: `git push origin feature/your-feature`
5. Open a pull request

## License

No license has been chosen yet.

## Author

**Datri Saranya Saladi**, B.Tech CSE (AI/ML), VIT-AP

- GitHub: [@datrisaladi](https://github.com/datrisaladi)
- Portfolio: [datri.dev](https://datri.dev)
- LinkedIn: [datri-saranya-saladi](https://www.linkedin.com/in/datri-saranya-saladi/)
