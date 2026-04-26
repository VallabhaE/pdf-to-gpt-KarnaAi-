# 🛡️ Karna GPT – AI Book Chatbot (RAG-based)

Karna GPT is a simple AI chatbot inspired by **Karna from the Mahabharata**.  
It reads a local file (TXT/PDF), understands the content, and answers questions based only on that data.

This project demonstrates a **Retrieval-Augmented Generation (RAG)** system using LangChain, FAISS, and Ollama.

---

## 🚀 Features

- 📄 Reads local file (`data.txt` / `data.pdf`)
- 🧠 Converts text into embeddings
- 🔍 Retrieves relevant context using FAISS (vector search)
- 🤖 Generates answers using LLM (Ollama - llama3)
- 💾 Saves embeddings locally (no recomputation)
- 🛡️ Responds in **Karna-style personality**
- 💬 Maintains short chat history

---

## 🧠 How It Works (Simple)

1. Load file → split into chunks  
2. Convert chunks into embeddings  
3. Store embeddings in FAISS (vector DB)  
4. When user asks a question:
   - Find relevant chunks (similarity search)
   - Send them as context to LLM
   - LLM generates answer

---

## 📁 Project Structure
