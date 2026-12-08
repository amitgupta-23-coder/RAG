# RAG Project – Document Question Answering System

A Retrieval-Augmented Generation (RAG) project that allows users to ask questions about documents and receive context-aware answers using Large Language Models (LLMs).

## 🚀 Features

- **PDF Document Loading:** Load and extract text from PDF documents.
- **Text Splitting:** Split large documents into smaller chunks using different text splitters.
- **Embeddings:** Convert text chunks into numerical vector representations using Hugging Face embeddings.
- **Vector Database:** Store and retrieve document embeddings using ChromaDB.
- **Semantic Search:** Retrieve relevant document chunks based on user queries.
- **MMR Retrieval:** Improve retrieval diversity by selecting relevant and less redundant chunks.
- **Multi-Query Retrieval:** Generate multiple query variations to improve document retrieval.
- **Arxiv Retrieval:** Retrieve research papers and related information.
- **LLM Integration:** Use Groq-powered LLMs to generate answers from retrieved context.
- **Streamlit Interface:** Interact with the RAG application through a web interface.

## 🛠️ Tech Stack

- Python
- LangChain
- Groq
- Hugging Face
- Sentence Transformers
- ChromaDB
- Streamlit
- PyPDF

## 📂 Project Structure

```text
RAG-Project/
│
├── document loaders/
│   ├── CharTextSplitter.py
│   ├── RecursiveCharacterTextSplitter.py
│   ├── TokenTextSplitter.py
│   ├── pdf.py
│   ├── text.py
│   ├── page.py
│   └── notes.txt
│
├── retrievers/
│   ├── arixv.py
│   ├── mmr.py
│   ├── multiquery.py
│   └── src/
│
├── vector store/
│   └── DB.py
│
├── create_database.py
├── main.py
├── app.py
├── requirements.txt
├── pyproject.toml
├── uv.lock
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/amitgupta-23-coder/RAG.git
```

### 2. Navigate to the project directory

```bash
cd RAG
```

### 3. Create a virtual environment

```bash
uv venv
```

### 4. Activate the environment (Windows)

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
uv sync
```

Alternatively:

```bash
pip install -r requirements.txt
```

### 6. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder with your actual API key.

### 7. Run the application

```bash
streamlit run app.py
```

## 🧠 How RAG Works

1. Load documents from PDF files.
2. Split documents into smaller chunks.
3. Generate embeddings for each chunk.
4. Store embeddings in ChromaDB.
5. Convert the user's question into an embedding.
6. Retrieve relevant document chunks.
7. Pass retrieved context and the question to the LLM.
8. Generate a context-aware response.

## 📚 Learning Outcomes

- Understanding Retrieval-Augmented Generation.
- Working with document loaders and text splitters.
- Understanding embeddings and vector databases.
- Implementing different retrieval strategies.
- Integrating LLMs with external knowledge sources.
- Building LLM-powered applications using LangChain.

## 👨‍💻 Author

**Amit Gupta**

- GitHub: [amitgupta-23-coder](https://github.com/amitgupta-23-coder)
- LinkedIn: [Amit Gupta](https://www.linkedin.com/in/amit-gupta-821202376/)
- LeetCode: [amit_gupta23](https://leetcode.com/u/amit_gupta23/)