# 🛢️ RAG Q&A Assistant for Oilfield Manuals (Gemini Version)

This project builds a **Retrieval-Augmented Generation (RAG)** system that lets engineers upload **manuals or SOPs** and ask technical questions.  
The system retrieves relevant document sections and answers using **Google Gemini** and **Hugging Face embeddings**.

---

## 🚀 Features

- Upload `.txt` or `.pdf` manuals into `data/docs/`
- Generates vector embeddings using `sentence-transformers`
- Stores them in a **FAISS index** for fast similarity search
- Uses **Gemini-1.5 Flash/Pro** for LLM answers
- Clean **Streamlit UI** for real-time Q&A

---

## 🧠 Architecture

1.Document ingestion

build_index.py scans data/docs/ for .txt and .pdf.

Documents are loaded and split into overlapping chunks using RecursiveCharacterTextSplitter (chunk_size=1000, overlap=200).

2.Embedding

Each chunk is converted to a vector using HuggingFace sentence-transformer (all-MiniLM-L6-v2).

3.Vector DB

Chunks + embeddings stored in a local FAISS index (faiss_index/).

4.Query / Retrieval

User types a query in Streamlit (app.py).

The system retrieves top-k chunks from FAISS.

5.Generation

Retriever results + user query are passed to Google Gemini (via langchain-google-genai) as the LLM; Gemini produces a grounded answer.

6.UI

Streamlit shows the answer and optionally the retrieved context chunks (for transparency).
