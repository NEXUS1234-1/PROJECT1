import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
 
st.set_page_config(page_title="PDF RAG Assistant", page_icon="📄", layout="centered")
st.title("📄 Ask Your PDF (Gemini + FAISS + LCEL)")
 
# Check if GOOGLE_API_KEY is already set via Codespaces Secrets
default_api_key = os.environ.get("GOOGLE_API_KEY", "")
 
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "Enter Gemini API Key",
        value=default_api_key,
        type="password"
    )
    uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
    st.markdown("---")
    st.caption("Answers are strictly grounded in your uploaded PDF with source page numbers.")
 
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
 
def extract_source_pages(docs):
    return sorted(set(doc.metadata.get("page", 0) + 1 for doc in docs))
 
@st.cache_resource(show_spinner="Processing PDF and generating FAISS index...")
def build_vector_store(file_bytes: bytes, api_key: str):
    os.environ["GOOGLE_API_KEY"] = api_key
 
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name
 
    try:
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
 
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_documents(docs)
 
        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        vector_store = FAISS.from_documents(chunks, embeddings)
        vector_store.save_local("faiss_index")
        return vector_store
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
 
if not api_key:
    st.info("👈 Please enter your **Gemini API Key** in the sidebar to start.")
elif not uploaded_file:
    st.info("👈 Please upload a **PDF file** in the sidebar.")
else:
    os.environ["GOOGLE_API_KEY"] = api_key
    vector_store = build_vector_store(uploaded_file.getvalue(), api_key)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
 
    prompt = ChatPromptTemplate.from_template("""
    You are a strict assistant. Answer the question using ONLY the provided context below.
    If the answer is not present in the context, reply with: "I cannot find the answer in the provided document."
    Do not use outside knowledge.
 
    Context:
    {context}
 
    Question: {question}
    """)
 
    rag_chain = (
        RunnableParallel(
            {
                "docs": retriever,
                "question": RunnablePassthrough()
            }
        )
        | RunnableParallel(
            {
                "answer": (
                    {
                        "context": RunnableLambda(lambda x: format_docs(x["docs"])),
                        "question": RunnableLambda(lambda x: x["question"]),
                    }
                    | prompt
                    | llm
                    | StrOutputParser()
                ),
                "source_pages": RunnableLambda(lambda x: extract_source_pages(x["docs"]))
            }
        )
    )
 
    query = st.text_input("Ask a question about your PDF:", placeholder="e.g., What is this document mainly about?")
 
    if query:
        with st.spinner("Searching document..."):
            result = rag_chain.invoke(query)
 
        st.subheader("Answer")
        st.write(result["answer"])
 
        st.subheader("Source Pages")
        if result["source_pages"]:
            pages_str = ", ".join(f"Page {p}" for p in result["source_pages"])
            st.success(f"📄 {pages_str}")
has context menu
R. Chaubey, Nitish is typing
