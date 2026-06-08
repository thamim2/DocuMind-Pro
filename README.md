# DocuMind-Pro 🤖

An advanced, fully offline Retrieval-Augmented Generation (RAG) chatbot that allows you to secure, index, and chat with multiple PDF documents simultaneously. Built using Streamlit, LangChain, ChromaDB, and Ollama.

## 🚀 Features

* **Multi-PDF Support:** Ingest and index multiple PDF files at the same time.
* **Performance Optimized:** Cached embedding model loading using Streamlit's `@st.cache_resource` for near-instant application reruns.
* **Strict Contextual Anchoring:** Enhanced prompt engineering that restricts the LLM to the provided document context to minimize hallucinations, featuring an "I don't know" fallback.
* **Transparent Source Citations:** Interactive UI expanders display the exact filename and page number references used to construct every response.
* **Fully Offline & Secure:** Local embeddings and local LLM execution guarantee your data never leaves your machine (no API keys, no internet required).

## 🧠 Architecture

1.  **Document Ingestion:** Multiple PDFs are processed, tagged with structural metadata (source name & page), and split into overlapping chunks via `RecursiveCharacterTextSplitter`.
2.  **Vector Storage:** Chunks are vectorized using cached HuggingFace Instruct Embeddings and persisted locally in a `Chroma` database.
3.  **Semantic Retrieval:** User queries trigger a similarity search to fetch the top 4 most relevant document fragments.
4.  **Context-Bounded Synthesis:** A structured system prompt combines the query and metadata-tagged contexts, handing it over to Ollama to generate verified answers.

## 🛠 Tech Stack

* **UI Frontend:** Streamlit
* **Orchestration Framework:** LangChain (Community, Core, and Text-Splitters)
* **Vector Database:** ChromaDB
* **Embeddings Model:** HuggingFace (`hkunlp/instructor-base`)
* **Local LLM Engine:** Ollama (`mistral`)

## ▶ Run Locally

### 1. Prerequisites
Ensure you have [Ollama](https://ollama.com/) installed and running on your machine. Pull the required model:
```bash
ollama run mistral

2. Installation
pip install streamlit langchain-community langchain-core langchain-text-splitters langchain-ollama langchain-chroma chromadb Transformer TQDM

3. Launch the Application
streamlit run chat_app_v1.py
