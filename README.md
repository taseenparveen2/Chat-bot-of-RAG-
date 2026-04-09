# 📄 PDF Chatbot (Groq + HuggingFace + LangChain)

An AI-powered chatbot that allows users to upload a PDF and ask questions about its content.  
Built using **RAG (Retrieval-Augmented Generation)** architecture.

---

## 🚀 Features

- 📄 Upload any PDF
- 💬 Chat with your document (ChatGPT-like UI)
- ⚡ Fast responses using Groq LLM
- 🧠 Context-aware answers using RAG
- 🔍 Semantic search using HuggingFace embeddings
- 📦 Vector storage using FAISS

---

## 🧠 Tech Stack

- **Frontend**: Streamlit  
- **LLM**: Groq (LLaMA 3.1)  
- **Embeddings**: HuggingFace (`all-MiniLM-L6-v2`)  
- **Framework**: LangChain  
- **Vector DB**: FAISS  

---

## ⚙️ How It Works (RAG Pipeline)

1. Load PDF  
2. Split text into chunks  
3. Convert chunks → embeddings  
4. Store in FAISS  
5. Retrieve relevant chunks  
6. Send context + query to LLM  
7. Generate final answer  

---

## 📂 Project Structure
