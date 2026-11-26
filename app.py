
import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Page configuration
st.set_page_config(
    page_title="Statistics AI Chatbot",
    page_icon="📚",
    layout="wide"
)

# Load API key
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)

api_key = os.getenv("NVIDIA_API")

if not api_key:
    st.error("NVIDIA API key not found. Please check your .env file.")
    st.stop()

# Custom CSS

# Custom CSS - Full Black Theme
st.markdown("""
<style>
.stApp {
    background-color: #0b0b0f;
    color: #ffffff;
}

[data-testid="stHeader"] {
    background-color: #0b0b0f;
}

[data-testid="stSidebar"] {
    background-color: #14141b;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

.main-title {
    text-align: center;
    color: #ffffff;
    font-size: 36px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #a1a1aa;
    font-size: 16px;
    margin-bottom: 25px;
}

[data-testid="stChatMessage"] {
    background-color: #18181f;
    border: 1px solid #30303a;
    border-radius: 15px;
    padding: 15px;
    color: #ffffff;
}

[data-testid="stChatInput"] {
    background-color: #18181f;
    border: 1px solid #44444f;
    border-radius: 15px;
}

[data-testid="stChatInput"] textarea {
    color: white !important;
}

.stMarkdown, .stCaption, p, label {
    color: #e5e7eb;
}

button[kind="secondary"] {
    background-color: #24242e;
    color: white;
    border: 1px solid #44444f;
}

</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-title">📚 Statistics AI Chatbot</div>',
            unsafe_allow_html=True)
st.markdown('<div class="subtitle">Ask questions from your Statistics PDF using AI</div>',
            unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("📖 Statistics Assistant")
    st.write("Your personal PDF learning assistant.")
    st.divider()
    st.success("NVIDIA AI Connected")
    st.info("Document: STATS.pdf")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Build RAG pipeline once
@st.cache_resource
def create_rag_pipeline():
    pdf_path = os.path.join(BASE_DIR, "document_loader", "STATS.pdf")

    if not os.path.isfile(pdf_path):
        raise FileNotFoundError("STATS.pdf not found in document_loader folder.")

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80
    )
    chunks = splitter.split_documents(docs)

    embeddings = FastEmbedEmbeddings()

    client = QdrantClient(location=":memory:")
    client.create_collection(
        collection_name="rag_collection",
        vectors_config=VectorParams(
            size=384,
            distance=Distance.COSINE
        )
    )

    vectorstore = QdrantVectorStore(
        client=client,
        collection_name="rag_collection",
        embedding=embeddings
    )

    vectorstore.add_documents(chunks)

    llm = ChatNVIDIA(
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        nvidia_api_key=api_key,
        temperature=0.2,
        max_completion_tokens=2500
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert tutor in Statistical Techniques. "
            "Answer accurately using ONLY the provided PDF context. "
            "If the answer is not available, clearly say so.\n\n"
            "Context:\n{context}"
        ),
        ("human", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    return retriever, chain, len(docs), len(chunks)

# Initialize pipeline
try:
    with st.spinner("Loading Statistics PDF and preparing AI..."):
        retriever, rag_chain, pages, chunks = create_rag_pipeline()

    st.caption(f"📄 PDF loaded: {pages} pages | {chunks} text chunks")

except Exception as e:
    st.error(f"Error loading PDF or AI pipeline: {e}")
    st.stop()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Welcome message
if not st.session_state.messages:
    st.info("👋 Welcome! Ask me anything about your Statistics PDF.")

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
question = st.chat_input("Ask a question from your Statistics PDF...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching PDF and generating answer..."):
            try:
                retrieved_docs = retriever.invoke(question)

                context = "\n\n".join(
                    doc.page_content for doc in retrieved_docs
                )

                answer = rag_chain.invoke({
                    "context": context,
                    "question": question
                })

                st.markdown(answer)

                # Show PDF sources
                with st.expander("📄 View PDF sources"):
                    for i, doc in enumerate(retrieved_docs, 1):
                        page = doc.metadata.get("page", "Unknown")
                        st.write(f"Source {i} — Page {page + 1 if isinstance(page, int) else page}")
                        st.write(doc.page_content[:500])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error(f"Something went wrong: {e}")
