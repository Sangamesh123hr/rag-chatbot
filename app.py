"""
RAG Chatbot - Streamlit + LangChain + DeepSeek

A production-ready RAG chatbot with streaming responses and evaluation insights.
"""

import streamlit as st
import os
import tempfile
from pathlib import Path
from datetime import datetime

# Page config
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Import our modules
from rag import RAGPipeline, DocumentProcessor
from scorer import LocalEmbeddingScorer


# ============================================================================
# Session State Initialization
# ============================================================================


def init_session_state():
    """Initialize session state variables."""

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None

    if "document_names" not in st.session_state:
        st.session_state.document_names = []

    if "api_key_configured" not in st.session_state:
        st.session_state.api_key_configured = False

    if "rag_pipeline" not in st.session_state:
        st.session_state.rag_pipeline = None

    if "processing" not in st.session_state:
        st.session_state.processing = False


# ============================================================================
# Sidebar Configuration
# ============================================================================


def render_sidebar():
    """Render the sidebar configuration panel."""

    with st.sidebar:
        st.header("⚙️ Configuration")

        # API Key
        st.subheader("🔑 API Key")
        api_key = st.text_input(
            "DeepSeek API Key",
            type="password",
            placeholder="sk-...",
            help="Get your key from platform.deepseek.com",
        )

        if api_key:
            st.session_state.api_key_configured = True
            os.environ["DEEPSEEK_API_KEY"] = api_key
            st.success("✅ API Key configured")

        # File Upload
        st.subheader("📄 Upload Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF or TXT files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            help="Upload legal documents to chat with",
        )

        # Process files
        if uploaded_files and st.session_state.api_key_configured:
            if st.button("🚀 Process Documents", type="primary"):
                with st.spinner("Processing documents..."):
                    process_documents(uploaded_files)

        # Document info
        if st.session_state.vector_store:
            st.success(f"✅ {len(st.session_state.document_names)} documents loaded")
            for doc_name in st.session_state.document_names:
                st.text(f"• {doc_name[:30]}...")

        # Clear chat
        st.divider()
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

        # Stats
        st.divider()
        st.caption(f"Messages: {len(st.session_state.chat_history)}")


def process_documents(uploaded_files):
    """Process uploaded documents into vector store."""

    try:
        # Create temp directory
        temp_dir = tempfile.mkdtemp()
        file_paths = []

        # Save uploaded files
        for uploaded_file in uploaded_files:
            file_path = Path(temp_dir) / uploaded_file.name
            file_path.write_bytes(uploaded_file.getvalue())
            file_paths.append(str(file_path))
            st.session_state.document_names.append(uploaded_file.name)

        # Initialize RAG pipeline
        st.session_state.rag_pipeline = RAGPipeline(
            api_key=os.environ.get("DEEPSEEK_API_KEY")
        )

        # Process documents
        st.session_state.rag_pipeline.process_documents(file_paths)
        st.session_state.vector_store = st.session_state.rag_pipeline.vector_store

        st.success("✅ Documents processed successfully!")

    except Exception as e:
        st.error(f"❌ Error processing documents: {str(e)}")


# ============================================================================
# Chat Interface
# ============================================================================


def render_chat():
    """Render the chat interface."""

    # Title
    st.title("🤖 RAG Chatbot")
    st.caption("Chat with your documents using DeepSeek R1")

    # Check if ready
    if not st.session_state.api_key_configured:
        st.info("👈 Configure your DeepSeek API key in the sidebar to start chatting")
        st.stop()

    if not st.session_state.vector_store:
        st.info("👈 Upload documents in the sidebar to start chatting")
        st.stop()

    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Show evaluation insights if available
            if message.get("insights"):
                with st.expander("📊 Evaluation Insights"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric(
                            "Relevance Score", f"{message['insights']['relevance']:.2f}"
                        )
                    with col2:
                        st.metric(
                            "Cosine Similarity", f"{message['insights']['cosine']:.3f}"
                        )

                    if message["insights"].get("reasoning"):
                        st.text("Thinking Process:")
                        st.code(message["insights"]["reasoning"][:500])

    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        handle_user_input(prompt)


def handle_user_input(prompt: str):
    """Handle user input and generate response."""

    # Add user message
    st.session_state.chat_history.append({"role": "user", "content": prompt})

    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Get response from RAG pipeline
                response = st.session_state.rag_pipeline.query(prompt)

                # Calculate metrics
                scorer = LocalEmbeddingScorer()
                ground_truth = response.get("answer", "")

                # Calculate cosine similarity
                if st.session_state.chat_history:
                    cosine = scorer.cosine_similarity(
                        ground_truth,
                        prompt,  # Use prompt as rough ground truth
                    )
                else:
                    cosine = 0.8

                # Display response
                st.markdown(response.get("answer", "No answer generated"))

                # Store insights
                insights = {
                    "relevance": response.get("relevance_score", 0.8) * 10,
                    "cosine": cosine,
                    "reasoning": response.get("reasoning", ""),
                    "sources": response.get("sources", []),
                }

                # Show evaluation insights
                with st.expander("📊 Evaluation Insights"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Relevance Score", f"{insights['relevance']:.1f}/10")
                    with col2:
                        st.metric("Cosine Similarity", f"{insights['cosine']:.3f}")

                    if insights.get("reasoning"):
                        st.text("Thinking Process (DeepSeek R1):")
                        st.code(insights["reasoning"][:500] + "...")

                    if insights.get("sources"):
                        st.text("Sources:")
                        for source in insights["sources"][:3]:
                            st.caption(f"• {source[:80]}...")

                # Add to history
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": response.get("answer", ""),
                        "insights": insights,
                    }
                )

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

                # Add error to history
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": f"Sorry, I encountered an error: {str(e)}",
                    }
                )


# ============================================================================
# Main App
# ============================================================================


def main():
    """Main application entry point."""

    # Initialize session state
    init_session_state()

    # Render UI
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
