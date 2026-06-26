# AI-Powered Customer Support Automation System

This project contains the source code for an automated customer support routing and response system. The application uses **LangGraph** to coordinate multi-agent workflows, **ChromaDB** for Retrieval-Augmented Generation (RAG) context lookup, and **SQLite** for persistent multi-turn conversational history.

---

## 1. Project Description

The system acts as an automated helpdesk that classifies, routes, and drafts responses to customer support queries:
- **Intent Classification & Routing**: Classifies customer queries into departments (*Sales, Technical, Billing, Account, or Memory Recall*) and routes them to dedicated department agents.
- **Retrieval-Augmented Generation (RAG)**: Connects to a Chroma vector database indexing company documentation, FAQs, policies, and manuals to retrieve factually accurate guidelines.
- **SQLite Conversational Memory**: Stores past queries and responses locally to recall customer context dynamically on memory queries.
- **Human-in-the-Loop Approval**: Pauses and prompts an administrator for approval on critical operations (refunds, cancellations, closures, management escalations).
- **QA Supervisor Node**: Polishes final responses for tone, accuracy, and formatting before returning the output.

---

## 2. System Architecture

The following diagram illustrates the compiled **LangGraph** execution workflow (rendered dynamically):

```mermaid
graph TD
    START --> intent_classification["Intent Classification Node"]
    
    intent_classification -- "intent == 'Memory'" --> memory_recall_check["Memory Recall Check Node"]
    intent_classification -- "intent != 'Memory'" --> department_routing["Department Routing Node"]
    
    department_routing --> memory_recall_check
    
    memory_recall_check -- "intent == 'Memory'" --> memory_recall["Memory Recall Agent Node"]
    memory_recall_check -- "intent != 'Memory'" --> rag_retrieval["RAG Retrieval Node"]
    
    rag_retrieval -- "department == 'sales_agent'" --> sales_agent["Sales Agent Node"]
    rag_retrieval -- "department == 'technical_agent'" --> technical_agent["Technical Agent Node"]
    rag_retrieval -- "department == 'billing_agent'" --> billing_agent["Billing Agent Node"]
    rag_retrieval -- "department == 'account_agent'" --> account_agent["Account Agent Node"]
    
    sales_agent --> human_approval["Human Approval Check Node"]
    technical_agent --> human_approval
    billing_agent --> human_approval
    account_agent --> human_approval
    
    human_approval --> supervisor_agent["QA Supervisor Node"]
    supervisor_agent --> save_conversation["Memory Storage Node"]
    
    memory_recall --> save_conversation
    
    save_conversation --> END
```

*For offline/static HTML viewers, the pre-rendered image is also embedded below:*

![System Architecture](workflow_diagram.png)

---

## 3. Project Directory Structure

```text
Supportflow_Ai/
│
├── documents/                  # Knowledge base source documents (TXT)
│   ├── company_policy.txt      # Billing, refund, and cancellation policies
│   ├── faq.txt                 # Frequently Asked Questions list
│   ├── pricing_guide.txt       # Software subscription plans and pricing
│   └── technical_manual.txt    # System requirements and technical troubleshooting
│
├── database/                   # Persistent storage folder
│   ├── memory.db               # SQLite conversation history database
│   └── vector_db/              # Chroma DB vectorized indexes directory (auto-rebuilt)
│
├── main.py                     # Entrypoint, LangGraph nodes, and CLI execution loop
├── router.py                   # Intent classifier and department routing rules
├── rag.py                      # ChromaDB connection, semantic chunking, and MMR retriever
├── memory.py                   # SQLite memory connections and history retrieval utilities
├── config.py                   # ChatOllama model configuration
├── test_supportflow.py         # Automated programmatic validation suite
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## 4. Dependencies & Models

This system is built using the following core components:
* **LLM**: Local instance of `qwen2.5:3b` hosted via **Ollama** (temperature=0 for factual RAG answers).
* **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` loaded via HuggingFace Embeddings.
* **Vector Store**: **Chroma** database using Maximal Marginal Relevance (MMR) search parameter for high semantic relevance and diversity.
* **Memory Database**: **SQLite** (using a local database file `database/memory.db`).
* **Workflow Framework**: **LangGraph** compiled StateGraph workflow.

---

## 5. Setup Steps

### Prerequisites
- **Python**: Version `3.10` or higher.
- **Ollama**: Installed and running locally.
  - Download Ollama from [ollama.com](https://ollama.com).
  - Run the following command to download the required LLM model:
    ```bash
    ollama pull qwen2.5:3b
    ```

### Installation
1. Clone or extract the project directory and open a terminal inside it.
2. Initialize and activate a Python virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 6. Run Instructions

### Run the Interactive CLI Demo
Start the command-line interface to interact with the support agents:
```bash
python main.py
```
- Enter a customer name and a query when prompted.
- Type `exit` in the customer name prompt to shut down the application.

### Run the Programmatic Test Suite
Run the automated script to execute the pre-seeded test scenarios:
```bash
python test_supportflow.py
```

---

## 7. SQLite Memory Schema

The local database file (`database/memory.db`) initializes automatically with the following schema:

```sql
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_name TEXT NOT NULL,
    customer_query TEXT NOT NULL,
    department TEXT NOT NULL,
    response TEXT NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
);
```
