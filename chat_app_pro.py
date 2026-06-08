import os
import streamlit as st
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

# ------------------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------------------
PERSIST_DIR = "chroma_store"
EMBED_MODEL = "hkunlp/instructor-base"
LLM_MODEL = "mistral"

# ------------------------------------------------------------------------------
# STREAMLIT UI
# ------------------------------------------------------------------------------
st.set_page_config(page_title="DocuMind-AI", layout="wide")
st.title("🤖 DocuMind-AI")
st.caption("Chat with your documents — fully offline 🔒")

uploaded_files = st.file_uploader(
    "📂 Upload one or more PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

# ------------------------------------------------------------------------------
# EMBEDDINGS & VECTOR STORE
# ------------------------------------------------------------------------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceInstructEmbeddings(model_name=EMBED_MODEL)

embeddings = load_embeddings()

def load_vectorstore():
    if os.path.exists(PERSIST_DIR):
        return Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings
        )
    return None

vectorstore = load_vectorstore()

# ------------------------------------------------------------------------------
# DOCUMENT INGESTION (Multi-PDF)
# ------------------------------------------------------------------------------
def ingest_pdfs(files: List):
    documents = []

    for file in files:
        temp_path = f"temp_{file.name}"
        with open(temp_path, "wb") as f:
            f.write(file.read())

        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        for d in docs:
            d.metadata["source"] = file.name

        documents.extend(docs)
        os.remove(temp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_documents(documents)

if uploaded_files:
    chunks = ingest_pdfs(uploaded_files)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR
    )
    vectorstore.persist()
    st.success("✅ Documents indexed successfully")

# ------------------------------------------------------------------------------
# LLM
# ------------------------------------------------------------------------------
llm = ChatOllama(model=LLM_MODEL, temperature=0.2)

# ------------------------------------------------------------------------------
# SESSION STATE
# ------------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# ------------------------------------------------------------------------------
# PROMPT TEMPLATE (Improved)
# ------------------------------------------------------------------------------
def build_prompt(query: str, docs: List):
    context = "\n\n".join(
        f"[Source: {d.metadata.get('source')} | Page {d.metadata.get('page')}]"
        f"\n{d.page_content}"
        for d in docs
    )

    return f"""
You are DocuMind-AI, an intelligent assistant that answers questions
ONLY using the provided context.

Rules:
- Use only the context below
- If answer is not found, say "I don't know"
- Cite sources clearly

Context:
{context}

Question:
{query}

Answer (with citations):
"""

# ------------------------------------------------------------------------------
# CHAT
# ------------------------------------------------------------------------------
if not vectorstore:
    st.warning("📄 Upload PDFs to start chatting")
else:
    query = st.text_input("💬 Ask a question")

    if query:
        retrieved_docs = vectorstore.similarity_search(query, k=4)
        prompt = build_prompt(query, retrieved_docs)

        response = llm.generate([[HumanMessage(content=prompt)]])
        answer = response.generations[0][0].text

        st.session_state.history.append((query, answer, retrieved_docs))

# ------------------------------------------------------------------------------
# DISPLAY CHAT
# ------------------------------------------------------------------------------
for q, a, docs in st.session_state.history:
    st.markdown(f"**You:** {q}")
    st.markdown(f"**DocuMind-AI:** {a}")

    with st.expander("📚 Sources"):
        for d in docs:
            st.markdown(
                f"- **{d.metadata.get('source')}**, page {d.metadata.get('page')}"
            )
    st.divider()
