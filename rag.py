"""
RAG Pipeline - Simple Version
"""

import os
import logging
from typing import List, Dict, Optional
from pathlib import Path

import httpx
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    RAG pipeline for document retrieval and question answering.
    """

    def __init__(
        self,
        api_key: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.api_key = api_key
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.vector_store = None
        self.documents = []
        self.embeddings = None

        # Initialize embeddings
        logger.info("Loading embedding model...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        logger.info("Embeddings loaded")

    def process_documents(self, file_paths: List[str]) -> Dict:
        """Process documents and create vector store."""
        logger.info(f"Processing {len(file_paths)} documents")
        self.documents = []

        for file_path in file_paths:
            try:
                path = Path(file_path)
                logger.info(f"Loading {path.name}")

                if path.suffix.lower() == ".pdf":
                    loader = PyPDFLoader(file_path)
                else:
                    loader = TextLoader(file_path)

                docs = loader.load()
                self.documents.extend(docs)
                logger.info(f"Loaded {len(docs)} pages from {path.name}")

            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")

        # Split documents
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        chunks = splitter.split_documents(self.documents)
        logger.info(f"Created {len(chunks)} chunks")

        # Create vector store
        self.vector_store = FAISS.from_documents(
            documents=chunks, embedding=self.embeddings
        )
        logger.info("Vector store created")

        return {
            "success": True,
            "num_documents": len(self.documents),
            "num_chunks": len(chunks),
        }

    def query(self, question: str, k: int = 4) -> Dict:
        """Query the RAG system."""
        if not self.vector_store:
            return {"answer": "No documents loaded", "sources": [], "reasoning": ""}

        # Retrieve relevant documents
        docs = self.vector_store.similarity_search(question, k=k)

        # Build context
        context = "\n\n".join([doc.page_content for doc in docs])

        # Build prompt
        prompt = f"""Based on the following context, answer the question.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

        # Call DeepSeek
        response = self._call_deepseek(prompt)

        return {
            "answer": response.get("content", "Error"),
            "sources": [doc.page_content for doc in docs],
            "reasoning": response.get("reasoning", ""),
            "relevance_score": 0.8,
        }

    def _call_deepseek(self, prompt: str) -> Dict:
        """Call DeepSeek R1 API."""
        import time

        start_time = time.time()

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": "deepseek-reasoner",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2048,
            "temperature": 0.7,
        }

        try:
            response = httpx.post(
                "https://api.deepseek.com/chat/completions",
                headers=headers,
                json=payload,
                timeout=120,
            )
            response.raise_for_status()
            data = response.json()

            choice = data["choices"][0]["message"]

            return {
                "content": choice.get("content", ""),
                "reasoning": choice.get("reasoning_content", ""),
                "latency_ms": (time.time() - start_time) * 1000,
            }

        except Exception as e:
            logger.error(f"API error: {e}")
            return {"content": f"Error: {e}", "reasoning": ""}
