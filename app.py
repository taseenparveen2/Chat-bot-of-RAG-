import streamlit as st
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from dotenv import load_dotenv

# Load env
load_dotenv()

st.set_page_config(page_title="PDF Chatbot", page_icon="📄")
st.title("💬 PDF Chatbot (Groq + HuggingFace + LangChain)")

# ---------------- SESSION STATE ---------------- #

if "messages" not in st.session_state:
    st.session_state.messages = []

if "qa" not in st.session_state:
    st.session_state.qa = None

if "current_file" not in st.session_state:
    st.session_state.current_file = None

# ---------------- FILE UPLOAD ---------------- #

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:

    # Check if new file uploaded
    if uploaded_file.name != st.session_state.current_file:

        # Clear old data
        st.session_state.messages = []
        st.session_state.qa = None
        st.session_state.current_file = uploaded_file.name

        # Save file
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.read())

        st.success("PDF uploaded successfully ✅")

        # ---------------- PROCESS PDF ---------------- #

        loader = PyPDFLoader("temp.pdf")
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )
        docs = splitter.split_documents(documents)

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        db = FAISS.from_documents(docs, embeddings)
        retriever = db.as_retriever()

        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=os.getenv("GROQ_API_KEY")
        )

        qa = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever
        )

        st.session_state.qa = qa

# ---------------- RESET BUTTON ---------------- #

if st.button("🔄 Reset Chat"):
    st.session_state.messages = []

# ---------------- DISPLAY CHAT ---------------- #

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------- CHAT INPUT ---------------- #

if prompt := st.chat_input("Ask something about the PDF..."):

    if st.session_state.qa is None:
        st.warning("⚠️ Please upload a PDF first")
    else:
        # Save user message
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking... 🤔"):
                response = st.session_state.qa.run(prompt)
                st.markdown(response)

        # Save assistant response
        st.session_state.messages.append(
            {"role": "assistant", "content": response}
        )