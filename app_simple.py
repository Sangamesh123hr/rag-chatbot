"""
Simple RAG Chatbot
"""

import streamlit as st
import os
import tempfile
from pathlib import Path
import time

# Page config
st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")

API_KEY = "sk-d6aaf104a9104ca4a19553b1a304eb9c"

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "docs_loaded" not in st.session_state:
    st.session_state.docs_loaded = False


def load_pdf_text(file_path):
    """Load PDF and extract text."""
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    except Exception as e:
        return f"Error: {e}"


def chunk_text(text, chunk_size=1000, overlap=200):
    """Simple text chunking."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def get_embeddings():
    """Get embedding model."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def create_vector_store(chunks):
    """Create FAISS vector store."""
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks)

    # Simple in-memory vector store (no FAISS for simplicity)
    return {"chunks": chunks, "embeddings": embeddings, "model": model}


def search_vector_store(vs, query, k=4):
    """Search vector store."""
    import numpy as np

    query_embedding = vs["model"].encode([query])[0]
    similarities = []

    for i, emb in enumerate(vs["embeddings"]):
        sim = np.dot(query_embedding, emb) / (
            np.linalg.norm(query_embedding) * np.linalg.norm(emb)
        )
        similarities.append((sim, i))

    similarities.sort(reverse=True)
    return [vs["chunks"][i] for _, i in similarities[:k]]


def query_deepseek(prompt):
    """Query DeepSeek R1."""
    import httpx

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": "deepseek-reasoner",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 2048,
        "temperature": 0.7,
    }

    response = httpx.post(
        "https://api.deepseek.com/chat/completions",
        headers=headers,
        json=payload,
        timeout=120,
    )

    if response.status_code == 200:
        data = response.json()
        choice = data["choices"][0]["message"]
        return choice.get("content", ""), choice.get("reasoning_content", "")
    else:
        return f"Error: {response.status_code}", ""


# UI
st.title("🤖 RAG Chatbot")
st.caption("Chat with your documents using DeepSeek R1")

# Sidebar
with st.sidebar:
    st.header("Configuration")

    # File upload
    st.subheader("📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files", type=["pdf"], accept_multiple_files=True
    )

    if uploaded_files and st.button("Process Documents", type="primary"):
        with st.spinner("Loading documents..."):
            all_chunks = []
            for file in uploaded_files:
                # Save to a permanent temp location
                temp_path = tempfile.gettempdir() + f"/rag_{file.name}"
                with open(temp_path, "wb") as f:
                    f.write(file.getvalue())

                text = load_pdf_text(temp_path)
                if not text.startswith("Error"):
                    chunks = chunk_text(text)
                    all_chunks.extend(chunks)

                # Try to delete, but don't fail if locked
                try:
                    import time

                    time.sleep(0.1)
                    os.unlink(temp_path)
                except:
                    pass

            if all_chunks:
                st.session_state.vector_store = create_vector_store(all_chunks)
                st.session_state.docs_loaded = True
                st.success(
                    f"✅ Loaded {len(all_chunks)} chunks from {len(uploaded_files)} files"
                )
            else:
                st.error("Failed to extract text")

    # Stats
    if st.session_state.docs_loaded:
        st.success("📚 Documents loaded")

    # Clear chat
    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# Chat
if not st.session_state.docs_loaded:
    st.info("👈 Upload a PDF in the sidebar to start chatting")
else:
    # Display chat
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("reasoning"):
                with st.expander("📊 Thinking"):
                    st.code(msg["reasoning"][:500])

    # Input
    if prompt := st.chat_input("Ask about your documents..."):
        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Search documents
        chunks = search_vector_store(st.session_state.vector_store, prompt, k=4)
        context = "\n\n".join(chunks[:2])

        # Query DeepSeek
        full_prompt = f"""Based on the following context, answer the question.

CONTEXT:
{context}

QUESTION:
{prompt}

ANSWER:"""

        with st.spinner("Thinking with DeepSeek R1..."):
            answer, reasoning = query_deepseek(full_prompt)

        # Display response
        with st.chat_message("assistant"):
            st.markdown(answer)
            with st.expander("📊 DeepSeek R1 Thinking"):
                st.code(reasoning[:500] if reasoning else "No reasoning available")

        # Save to history
        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer, "reasoning": reasoning}
        )
