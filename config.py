# ==========================================================
# Configuration File
# AI-Powered Customer Support Automation System
# ==========================================================

from langchain_ollama import ChatOllama
from rich.console import Console

# Rich console for formatted output
console = Console()

# Initialize Ollama LLM
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)