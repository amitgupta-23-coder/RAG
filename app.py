
import streamlit as st
import os
import tempfile
import hashlib
import chromadb

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


# Load environment variables
load_dotenv()


# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="Book Chat AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Book Chat AI")
st.caption("Upload a book and ask questions using RAG")


# -----------------------------
# LOAD MODELS
# -----------------------------

@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_llm():
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is not configured")

    return ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=api_key
    )

embedding_model = load_embedding_model()
llm = load_llm()


# -----------------------------
# PROMPT TEMPLATE
# -----------------------------

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)


# -----------------------------
# SESSION STATE
# -----------------------------

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "book_hash" not in st.session_state:
    st.session_state.book_hash = None


# -----------------------------
# SIDEBAR - UPLOAD BOOK
# -----------------------------

with st.sidebar:

    st.header("📖 Upload Your Book")

    uploaded_file = st.file_uploader(
        "Choose a PDF book",
        type=["pdf"]
    )

    if uploaded_file is not None:

        st.success(f"Selected: {uploaded_file.name}")

        if st.button("Process Book", use_container_width=True):

            try:
                with st.spinner("Processing your book..."):

                    # Save uploaded PDF temporarily
                    pdf_bytes = uploaded_file.getvalue()

                    book_hash = hashlib.md5(
                        pdf_bytes
                    ).hexdigest()

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(pdf_bytes)
                        temp_path = temp_file.name

                    try:
                        # Load PDF
                        loader = PyPDFLoader(temp_path)
                        docs = loader.load()

                    finally:
                        os.unlink(temp_path)

                    if not docs:
                        raise ValueError("No pages found in this PDF.")

                    # Split into chunks
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )

                    chunks = splitter.split_documents(docs)

                    if not chunks:
                        raise ValueError("No text chunks found in this PDF.")

                    # Create unique Chroma collection
                    collection_name = f"book_{book_hash[:24]}"

                    client = chromadb.PersistentClient(
                        path="chroma_db"
                    )

                    # Avoid duplicate chunks if the same book
                    # is processed again
                    try:
                        client.delete_collection(collection_name)
                    except Exception:
                        pass

                    # Store embeddings in ChromaDB
                    vectorstore = Chroma.from_documents(
                        documents=chunks,
                        embedding=embedding_model,
                        collection_name=collection_name,
                        persist_directory="chroma_db"
                    )

                    # Create retriever
                    retriever = vectorstore.as_retriever(
                        search_type="mmr",
                        search_kwargs={
                            "k": 4,
                            "fetch_k": 10,
                            "lambda_mult": 0.5
                        }
                    )

                    st.session_state.retriever = retriever
                    st.session_state.book_hash = book_hash
                    st.session_state.messages = []

                st.success("Book processed successfully! 🎉")

            except Exception as e:
                st.error(f"Error processing book: {e}")

    st.divider()

    if st.session_state.retriever is not None:

        st.success("Book is ready for chatting!")

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


# -----------------------------
# MAIN CHAT INTERFACE
# -----------------------------

if st.session_state.retriever is None:

    st.info(
        "👈 Upload a PDF book from the sidebar "
        "and click Process Book to get started."
    )

else:

    st.subheader("💬 Chat with your book")

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User input
    query = st.chat_input(
        "Ask something about your book..."
    )

    if query:

        # Display user message
        st.session_state.messages.append(
            {
                "role": "user",
                "content": query
            }
        )

        with st.chat_message("user"):
            st.markdown(query)

        # Generate response
        with st.chat_message("assistant"):

            with st.spinner("Searching your book..."):

                try:
                    # Retrieve relevant chunks
                    docs = st.session_state.retriever.invoke(
                        query
                    )

                    # Create context
                    context = "\n\n".join(
                        [doc.page_content for doc in docs]
                    )

                    # Generate prompt
                    final_prompt = prompt.invoke(
                        {
                            "context": context,
                            "question": query
                        }
                    )

                    # Get LLM response
                    response = llm.invoke(final_prompt)

                    answer = response.content

                    st.markdown(answer)

                    # Save assistant response
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )

                except Exception as e:
                    st.error(f"Error generating answer: {e}")
