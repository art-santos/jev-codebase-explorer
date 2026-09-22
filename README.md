# ⚡ Code Fast RAG: Ultra-Fast Agentic File Editor

Code Fast RAG is a blazing-fast, deterministic code manipulation tool that utilizes **Decision Models** to search, read, edit, and update your codebase. 

Traditional AI coding agents are bottlenecked by autoregressive Large Language Models (LLMs) that slowly generate text token-by-token. Code Fast RAG flips the script by leveraging small, ultra-fast **Decision and Classification Models** optimized for a parallel-sampler architecture. Instead of waiting seconds for a generative LLM to "think," Code Fast RAG executes file classifications, search boundary prunings, and edit routing in **70 to 500 milliseconds**.

## 🛑 The Problem with Standard Agents
Most AI agents lack specialized, lightweight decision tools. When left to manage codebase edits on their own, they quickly fall into bad structural patterns:
*   **Bloated Tooling:** They frequently generate massive, complex Python scripts just to execute basic text search-and-replace edits.
*   **Redundant Ingestion:** They sequentially query huge batches of files or redundantly read the exact same file multiple times trying to build context.
*   **Token Burn:** This architectural loop leads to extreme latency, massive token costs, and high hallucination rates during code navigation.

## 🚀 Key Features

*   **Intelligent Agentic Search:** Narrows down files without wasting API tokens by replacing heavy LLM loops with fast, internal decision logic.
*   **Instant File Classification:** Classifies incoming snippets or files to their correct architectural modules dynamically via structured choice primitives.
*   **Predictable Decisions:** Uses highly calibrated confidence routing to ensure near-zero hallucinations during code navigation.
*   **High-Velocity Edits:** Bypasses conversational bloat—going straight from a code state to structured file operations (Create, Read, Update, Delete).

## 🛠️ How It Works (Algorithmic Pipeline)

Code Fast RAG optimizes your workflow by combining specialized retrieval and decision architectures:

1. **Locate (Geometric Distance Matching):** Rapidly narrows down file targets across massive codebases by calculating **Cosine Similarity** over vector embeddings (using algorithms like **HNSW**).
2. **Evaluate (Feed-Forward Attention):** Passes the target file state to a **Decision Model**, which instantly judges the code structure using a **Parallel Single-Pass Evaluation Algorithm** via its feed-forward attention layers. 
3. **Execute:** Bypasses script generation completely, translating the model's typed verdicts directly into immediate, deterministic file-system edits.
