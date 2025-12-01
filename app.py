from __future__ import annotations

import os
import io
import zipfile
import tempfile
from typing import List

import pandas as pd
import streamlit as st

from dotenv import load_dotenv

# Detect import issues early and show actionable instructions in the UI
IMPORT_ERROR = None
try:
    # LangChain imports (best-effort; friendly errors below)
    from langchain.schema import Document
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain.vectorstores import Chroma, FAISS
    from langchain.retrievers import TimeWeightedRetriever
    from langchain.chains import RetrievalQA
    # Chat & embeddings from Google's GenAI integration
    try:
        from langchain.chat_models import ChatGoogleGenerativeAI
        from langchain.embeddings import GoogleGenerativeAIEmbeddings
    except Exception:
        # fallback module names (some installs may expose different package paths)
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
except Exception as e:
    IMPORT_ERROR = str(e)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def ensure_env_loaded():
    # Load .env if present
    load_dotenv(os.path.join(BASE_DIR, ".env"))
    # Streamlit secrets override (for deployment) preferred
    key = os.getenv("GOOGLE_API_KEY") or st.secrets.get("GOOGLE_API_KEY", None)
    token_limit = os.getenv("TOKEN_LIMIT") or st.secrets.get("TOKEN_LIMIT", None)
    if not key:
        st.error("Missing `GOOGLE_API_KEY`. Add it to a local `.env` file or to Streamlit `secrets`.")
        st.stop()
    try:
        token_limit = int(token_limit) if token_limit is not None else 70
    except Exception:
        token_limit = 70
    return key, token_limit


def find_main_csv(extract_dir: str) -> str:
    csv_files = []
    for root, _, files in os.walk(extract_dir):
        for f in files:
            if f.lower().endswith(".csv"):
                full = os.path.join(root, f)
                size = os.path.getsize(full)
                csv_files.append((full, size))
    if not csv_files:
        return ""
    # pick largest CSV (likely main dataset)
    csv_files.sort(key=lambda x: x[1], reverse=True)
    return csv_files[0][0]


def csv_to_documents(df: pd.DataFrame) -> List[Document]:
    docs = []
    # heuristic fields to merge into content
    text_fields = [c for c in df.columns if c.lower() in ("title", "name", "product_name", "description", "details", "short_description")]
    if not text_fields:
        # fallback: use all text-like fields
        text_fields = [c for c in df.columns if df[c].dtype == object][:5]

    for idx, row in df.iterrows():
        parts = []
        for f in text_fields:
            val = row.get(f, None)
            if pd.notna(val):
                parts.append(f"{f}: {val}")
        # if no selected text fields found, join several columns
        if not parts:
            parts = [f"{c}: {row[c]}" for c in df.columns[:5] if pd.notna(row[c])]

        content = "\n".join(parts)
        metadata = {"row_index": int(idx)}
        # include a few identifier fields if present
        for idc in ("id", "product_id", "sku"):
            if idc in df.columns:
                metadata[idc] = row.get(idc)

        docs.append(Document(page_content=content, metadata=metadata))
    return docs


def build_vector_store(docs: List[Document], embeddings, db_choice: str, persist_dir: str = "chroma_db"):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    if db_choice == "Chroma":
        vectordb = Chroma.from_documents(chunks, embeddings, persist_directory=persist_dir)
        try:
            vectordb.persist()
        except Exception:
            pass
    else:
        vectordb = FAISS.from_documents(chunks, embeddings)
    return vectordb


def main():
    st.set_page_config(page_title="E‑commerce RAG Chatbot", layout="wide")

    # dark theme styling
    st.markdown(
        """
        <style>
        .stApp { background-color: #0b0b0b; color: #e6e6e6; }
        .stButton>button { background-color: #111111; color: #fff; }
        .stTextInput>div>div>input { background-color: #111; color: #fff; }
        .stFileUploader>div { background-color: #111; color: #fff; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # If imports failed at module import time, show clear instructions and stop early.
    if IMPORT_ERROR:
        st.title("Missing dependencies — quick fix")
        st.error("LangChain / Google GenAI integration imports failed: \n\n" + IMPORT_ERROR)
        st.markdown("**To install dependencies and run locally (PowerShell)**")
        st.code(
            r"""
cd 'C:\Users\HP\OneDrive\Desktop\Ecommerce\ecom-chatbot'
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py --server.port 8502
""",
            language="powershell",
        )
        st.info("I'll attempt to create a venv and install packages if you ask me to.")
        st.stop()

    key, token_limit = ensure_env_loaded()

    # Sidebar controls
    st.sidebar.header("E‑commerce RAG settings")
    model_choice = st.sidebar.selectbox("LLM model", ["gemini-1.5-flash", "gemini-1.5-pro"], index=0)
    db_choice = st.sidebar.radio("Vector DB", ["Chroma", "FAISS"], index=0)
    show_catalog = st.sidebar.checkbox("Show Product Catalog", value=False)
    if st.sidebar.button("Clear Chat History"):
        st.session_state.clear()

    # initialize session state
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "vectordb" not in st.session_state:
        st.session_state["vectordb"] = None
    if "df" not in st.session_state:
        st.session_state["df"] = None

    # Auto-load dataset present in the project folder (useful for local runs)
    try:
        local_data_dir = os.path.join(BASE_DIR, "E-Commerce_Participants_Data")
        if os.path.isdir(local_data_dir) and not st.session_state.get("vectordb"):
            # prefer Train.csv, then Test.csv, else pick largest CSV
            preferred = ["Train.csv", "train.csv", "Test.csv", "test.csv"]
            csv_path = None
            for p in preferred:
                candidate = os.path.join(local_data_dir, p)
                if os.path.exists(candidate):
                    csv_path = candidate
                    break
            if not csv_path:
                # pick largest CSV in folder
                csvs = [os.path.join(local_data_dir, f) for f in os.listdir(local_data_dir) if f.lower().endswith('.csv')]
                if csvs:
                    csv_path = max(csvs, key=lambda x: os.path.getsize(x))

            if csv_path:
                try:
                    df_local = pd.read_csv(csv_path, low_memory=False)
                except Exception:
                    df_local = pd.read_csv(csv_path, encoding_errors="replace")
                st.session_state["df"] = df_local
                st.info(f"Auto-loaded local dataset: {os.path.basename(csv_path)} ({len(df_local)} rows)")
                # build vector store automatically
                try:
                    docs_local = csv_to_documents(df_local)
                    embeddings_local = GoogleGenerativeAIEmbeddings()
                    vectordb_local = build_vector_store(docs_local, embeddings_local, db_choice)
                    st.session_state["vectordb"] = vectordb_local
                    st.success("Local dataset indexed and ready — ask questions now.")
                except Exception as e:
                    st.warning(f"Failed to index local dataset: {e}")
    except Exception:
        # non-fatal auto-load errors should not break the app
        pass

    left, right = st.columns([3, 1])

    with left:
        st.title("E‑commerce Chatbot — RAG (Gemini + LangChain)")

        uploaded = st.file_uploader("Upload Kaggle ZIP dataset (products/catalog)", type=["zip"])

        if uploaded is not None:
            with st.spinner("Processing ZIP and extracting CSV..."):
                with tempfile.TemporaryDirectory() as tmpdir:
                    try:
                        z = zipfile.ZipFile(io.BytesIO(uploaded.read()))
                        z.extractall(tmpdir)
                    except Exception as e:
                        st.error(f"Failed to extract ZIP: {e}")
                        st.stop()

                    csv_path = find_main_csv(tmpdir)
                    if not csv_path:
                        st.error("No CSV found inside ZIP.")
                        st.stop()

                    try:
                        df = pd.read_csv(csv_path, low_memory=False)
                    except Exception:
                        # try with UTF-8 fallback
                        df = pd.read_csv(csv_path, encoding_errors="replace")

                    st.session_state["df"] = df
                    st.success(f"Loaded CSV: {os.path.basename(csv_path)} — {len(df)} rows")

                    if show_catalog:
                        st.dataframe(df.head(100))

                    # convert to langchain docs and build vector store
                    docs = csv_to_documents(df)

                    embeddings = GoogleGenerativeAIEmbeddings()

                    try:
                        vectordb = build_vector_store(docs, embeddings, db_choice)
                    except Exception as e:
                        st.error(f"Failed to create vector store: {e}")
                        st.stop()

                    st.session_state["vectordb"] = vectordb
                    st.success("Vector store ready — you can ask questions now.")

        # Chat area
        st.subheader("Chat")

        chat_container = st.container()

        # show messages
        for i, item in enumerate(st.session_state["history"]):
            role = item.get("role")
            text = item.get("text")
            if role == "user":
                st.chat_message("user", avatar="🧑").write(text)
            else:
                st.chat_message("assistant").write(text)

        user_input = st.chat_input("Ask about products or recommendations...")
        if user_input:
            st.session_state["history"].append({"role": "user", "text": user_input})

            if not st.session_state.get("vectordb"):
                st.error("No dataset indexed yet. Please upload a Kaggle ZIP to proceed.")
            else:
                # create retriever and QA pipeline
                retriever = st.session_state["vectordb"].as_retriever(search_kwargs={"k": 4})

                llm = ChatGoogleGenerativeAI(model=model_choice, max_output_tokens=int(token_limit), temperature=0.1)

                qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True)

                with st.spinner("Generating answer..."):
                    try:
                        out = qa({"query": user_input})
                        answer = out.get("result") or out.get("answer") or str(out)
                        source_docs = out.get("source_documents") or []
                    except Exception as e:
                        st.error(f"LLM/QA error: {e}")
                        answer = "I'm having trouble answering right now."
                        source_docs = []

                # enforce short/crisp — system prompt behavior also helps
                # Append assistant message
                st.session_state["history"].append({"role": "assistant", "text": answer})
                st.chat_message("assistant").write(answer)

                if source_docs:
                    with st.expander("Sources / product excerpts"):
                        for sd in source_docs:
                            md = sd.metadata or {}
                            st.write("-", sd.page_content[:400])
                            st.write("  - metadata:", md)

    with right:
        st.markdown("---")
        st.header("Settings & Info")
        st.write(f"**Model:** {model_choice}")
        st.write(f"**Vector DB:** {db_choice}")
        st.write(f"**Token limit:** {token_limit} tokens")
        st.write("**System behaviour:**\nYou are an intelligent E-commerce Assistant. Provide product recommendations, comparisons, and answers strictly based on uploaded catalog data. Keep responses short (max 50–70 tokens). Use bullet points where needed. If unsure, ask for clarification.")
        st.markdown("---")
        if st.button("Run real RAG test (uses Gemini & embeddings)"):
            if not st.session_state.get("vectordb"):
                st.error("No vector store ready. Upload dataset or ensure local dataset is indexed.")
            else:
                with st.spinner("Running RAG test..."):
                    try:
                        retriever = st.session_state["vectordb"].as_retriever(search_kwargs={"k": 4})
                        llm = ChatGoogleGenerativeAI(model=model_choice, max_output_tokens=int(token_limit), temperature=0.0)
                        qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True)
                        test_query = "Recommend 3 top-rated products in beauty category with a short one-line reason each."
                        out = qa({"query": test_query})
                        ans = out.get("result") or out.get("answer") or str(out)
                        st.subheader("RAG Test Answer")
                        st.write(ans)
                        if out.get("source_documents"):
                            with st.expander("Sources"):
                                for sd in out.get("source_documents", [])[:4]:
                                    st.write(sd.page_content[:400])
                                    st.write(sd.metadata)
                                    st.write("---")
                    except Exception as e:
                        st.error(f"RAG test failed: {e}")


if __name__ == "__main__":
    main()
