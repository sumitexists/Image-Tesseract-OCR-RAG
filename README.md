<p align="center">
  <img src="assets/rag_architecture.jpg" alt="RAG Pipeline Architecture" width="100%"/>
</p>

<h1 align="center">🧠 RAG Pipeline — Image-to-Knowledge Q&A System</h1>

<p align="center">
  <em>Extract text from images, embed it into a vector store, and ask intelligent questions — all locally, no cloud APIs needed.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/FastAPI-0.140+-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/Ollama-Local_LLM-FF6F00?style=for-the-badge&logo=ollama&logoColor=white" alt="Ollama"/>
  <img src="https://img.shields.io/badge/ChromaDB-Vector_Store-7C3AED?style=for-the-badge" alt="ChromaDB"/>
  <img src="https://img.shields.io/badge/Tesseract-OCR-2496ED?style=for-the-badge" alt="Tesseract"/>
</p>

---

## 📌 Overview

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline that lets you:

1. **Upload images** containing text (documents, screenshots, notes, etc.)
2. **Extract text** from images using Tesseract OCR
3. **Generate embeddings** using Ollama's `nomic-embed-text` model
4. **Store** the embeddings in ChromaDB — a persistent vector database
5. **Query** the stored knowledge using natural language and get AI-generated answers powered by `qwen2.5-coder:7b`

Everything runs **100% locally** — no OpenAI keys, no cloud dependencies.

---

## 🏗️ Architecture

The pipeline has two main flows:

### 📤 Ingestion Flow
```
Image Upload → FastAPI → Tesseract OCR → Text Extraction
                                              ↓
                                    Ollama (nomic-embed-text)
                                              ↓
                                        ChromaDB Storage
```

### 🔍 Query Flow
```
User Query → FastAPI → Ollama Embedding → ChromaDB Similarity Search
                                                    ↓
                                          Top-3 Relevant Chunks
                                                    ↓
                                      Ollama (qwen2.5-coder:7b)
                                                    ↓
                                          Generated Answer
```

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Backend** | FastAPI | REST API with async support |
| **OCR** | Tesseract (pytesseract) | Text extraction from images |
| **Embeddings** | Ollama (`nomic-embed-text`) | Vector embedding generation |
| **Vector Store** | ChromaDB | Persistent similarity search |
| **LLM** | Ollama (`qwen2.5-coder:7b`) | Answer generation from context |
| **Package Manager** | uv | Fast Python dependency management |

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.13+**
- **[Ollama](https://ollama.ai/)** installed and running
- **[Tesseract OCR](https://github.com/tesseract-ocr/tesseract)** installed on your system
- **uv** (recommended) or pip

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/rag-project.git
cd rag-project

# Install dependencies using uv
uv sync

# Or using pip
pip install -r requirements.txt
```

### Pull Required Ollama Models

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5-coder:7b
```

### Run the Server

```bash
fastapi dev backend/main.py
```

The API will be available at `http://127.0.0.1:8000`

---

## 📡 API Endpoints

### `POST /` — Upload Image

Upload an image to extract text, generate embeddings, and store in the vector database.

```bash
curl -X POST "http://127.0.0.1:8000/" \
  -F "file=@document.png"
```

**Response:**
```json
{
  "status": "success",
  "message": "Text received. Processing with Ollama in the background."
}
```

### `POST /query` — Ask a Question

Query the stored knowledge base with a natural language question.

```bash
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What does this document say about X?"}'
```

**Response:**
```json
{
  "Response": "Based on the context, the document states that..."
}
```

---

## 📁 Project Structure

```
rag-project/
├── backend/
│   ├── main.py              # FastAPI app with endpoints
│   └── backgroundtasks.py   # OCR, embedding & query logic
├── assets/
│   └── rag_architecture.jpg # Architecture diagram
├── main.py                  # Entry point
├── pyproject.toml           # Project config & dependencies
├── requirements.txt         # Pip requirements
└── .gitignore
```

---

## 🗺️ Roadmap

- [x] Image upload with OCR text extraction
- [x] Vector embedding generation with Ollama
- [x] ChromaDB persistent storage
- [x] RAG-based Q&A with context retrieval
- [ ] PDF document support
- [ ] Multi-page document processing
- [ ] Frontend UI (React / Next.js)
- [ ] Conversation memory & chat history
- [ ] Support for multiple LLM models
- [ ] Docker containerization
- [ ] Batch document ingestion

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  Built with ❤️ using FastAPI, Ollama, ChromaDB & Tesseract
</p>
