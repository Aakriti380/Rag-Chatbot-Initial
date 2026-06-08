# Pure Python RAG Pipeline (No Framework Architecture)

A lightweight, high-performance Retrieval-Augmented Generation (RAG) system built entirely from scratch using native Python scripts. This implementation intentionally completely cuts out orchestration frameworks like LangChain or LlamaIndex to maximize architecture control and eliminate external library overhead.

The pipeline utilizes **Chroma DB** for local geometric vector storage and the official **Google Gemini API** for generating fact-grounded, context-aware textual answers.

---

## 🚀 Key Architectural Features

- **Zero-Framework Dependencies**: No hidden wrapper abstractions. Pure, explicit client integrations.
- **Custom Sliding Window Chunking**: Features a custom-built recursive text chunking algorithm with character padding overlaps, preventing context fragmentation.
- **Local Persistence Vector Database**: Employs an on-disk instance of `ChromaDB` for instant setup without requiring heavy server setups.
- **Strict Anti-Hallucination Prompting**: The engine enforces deterministic rules on the LLM layer (`gemini-2.5-flash`), commanding it to strictly return default fallback messages instead of inventing arbitrary data.
- **Interactive Terminal Workflow**: Provides a continuous runtime conversational command-line environment for intuitive testing.

---

## 📂 Project Structure

```text
simple-rag-app/
│
├── .env                  # Local secret storage (Git ignored)
├── .gitignore            # Disables tracking for local databases and variables
├── requirements.txt      # Python system dependencies
├── data.txt              # Custom knowledge base text file
├── app.py                # Main RAG execution script
└── README.md             # Repository documentation