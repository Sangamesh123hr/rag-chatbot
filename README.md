# RAG Chatbot

> Chat with your documents using Streamlit + DeepSeek R1

A production-ready RAG chatbot that lets you upload PDFs and chat with them using DeepSeek R1 for reasoning.

## Features

- 📄 **Document Upload** - Upload PDFs and text files
- 🔍 **RAG Pipeline** - FAISS vector store with local embeddings
- 🤖 **DeepSeek R1** - Chain-of-thought reasoning
- 📊 **Evaluation Insights** - Relevance scores and similarity metrics
- 💬 **Chat Interface** - Clean, modern chat UI
- 🔒 **Privacy** - Local embeddings, no data sent to third parties

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## How to Use

1. **Enter API Key** - Get your DeepSeek API key from [platform.deepseek.com](https://platform.deepseek.com)
2. **Upload Documents** - Upload PDFs or text files
3. **Process** - Click "Process Documents" to create the vector store
4. **Chat** - Ask questions about your documents!

## Tech Stack

- **UI**: Streamlit
- **RAG**: LangChain + FAISS
- **Embeddings**: sentence-transformers (local, free!)
- **LLM**: DeepSeek R1 (reasoning model)
- **Metrics**: Local similarity scoring

## Screenshots

```
┌─────────────────────────────────────────┐
│ 🤖 RAG Chatbot                         │
├─────────────────────────────────────────┤
│                                         │
│  [User] What are the payment terms?     │
│                                         │
│  [Assistant] Based on the contract...   │
│  📊 Evaluation Insights                  │
│  Relevance: 8.5/10                      │
│  Cosine: 0.923                         │
│  Thinking: Hmm, the user is asking...   │
│                                         │
└─────────────────────────────────────────┘
```

## Pricing

| Service | Cost |
|---------|------|
| DeepSeek V3 | $0.27/1M input |
| DeepSeek R1 | $0.55/1M input |
| Embeddings | FREE (local!) |

## Project Structure

```
rag-chatbot/
├── app.py           # Main Streamlit app
├── rag.py           # RAG pipeline
├── async_client.py  # DeepSeek client
├── scorer.py        # Local embedding scorer
└── requirements.txt
```

---

Built with Streamlit + LangChain + DeepSeek
