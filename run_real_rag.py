import os
import toml
import pandas as pd

# Defer langchain imports to runtime to show helpful errors if missing
Document = None
RecursiveCharacterTextSplitter = None
FAISS = None
GoogleGenerativeAIEmbeddings = None
ChatGoogleGenerativeAI = None
RetrievalQA = None


def load_secrets(path=".streamlit/secrets.toml"):
    if not os.path.exists(path):
        return {}
    return toml.load(path)


def csv_to_documents(df: pd.DataFrame):
    docs = []
    # heuristic: use up to 5 text-like columns
    text_cols = [c for c in df.columns if df[c].dtype == object][:5]
    for idx, row in df.iterrows():
        parts = []
        for c in text_cols:
            val = row.get(c)
            if pd.notna(val):
                parts.append(f"{c}: {val}")
        content = "\n".join(parts) if parts else " | ".join(str(row[c]) for c in df.columns[:5])
        docs.append(Document(page_content=content, metadata={"row_index": int(idx)}))
    return docs


def main():
    base = os.path.dirname(__file__)
    secrets = load_secrets(os.path.join(base, ".streamlit/secrets.toml"))
    key = secrets.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    token_limit = int(secrets.get("TOKEN_LIMIT", 70))
    if not key:
        print("No GOOGLE_API_KEY found in .streamlit/secrets.toml or environment. Aborting.")
        return

    # set env for Google client libraries
    os.environ["GOOGLE_API_KEY"] = key

    data_path = os.path.join(base, "E-Commerce_Participants_Data", "Train.csv")
    if not os.path.exists(data_path):
        # find any CSV
        folder = os.path.join(base, "E-Commerce_Participants_Data")
        csvs = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".csv")]
        if not csvs:
            print("No CSV dataset found in E-Commerce_Participants_Data")
            return
        data_path = max(csvs, key=lambda x: os.path.getsize(x))

    print("Loading:", data_path)
    df = pd.read_csv(data_path, low_memory=False)
    print("Rows:", len(df))

    # Import langchain elements now
    global Document, RecursiveCharacterTextSplitter, FAISS, GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI, RetrievalQA
    # Flexible imports to handle different LangChain package layouts
    try:
        try:
            from langchain.schema import Document
        except Exception:
            from langchain.docstore.document import Document

        try:
            from langchain.text_splitter import RecursiveCharacterTextSplitter
        except Exception:
            from langchain.text_splitters import RecursiveCharacterTextSplitter

        try:
            from langchain.vectorstores import FAISS
        except Exception:
            from langchain.vectorstores.faiss import FAISS

        # embeddings and chat model - may live in langchain_google_genai wrapper
        try:
            from langchain.embeddings import GoogleGenerativeAIEmbeddings
        except Exception:
            try:
                from langchain_google_genai import GoogleGenerativeAIEmbeddings
            except Exception:
                GoogleGenerativeAIEmbeddings = None

        try:
            from langchain.chat_models import ChatGoogleGenerativeAI
        except Exception:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
            except Exception:
                ChatGoogleGenerativeAI = None

        try:
            from langchain.chains import RetrievalQA
        except Exception:
            RetrievalQA = None

    except Exception as e:
        print("Failed to import LangChain components:", e)
        print("Ensure packages are installed in the venv: pip install -r requirements.txt")
        return

    if GoogleGenerativeAIEmbeddings is None or ChatGoogleGenerativeAI is None or RetrievalQA is None:
        print("One or more LangChain/Google GenAI integration modules not available. Please verify `langchain-google-genai` is installed.")
        return

    docs = csv_to_documents(df)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    print("Created chunks:", len(chunks))

    # build embeddings and FAISS index
    embeddings = GoogleGenerativeAIEmbeddings()
    vectordb = FAISS.from_documents(chunks, embeddings)

    retriever = vectordb.as_retriever(search_kwargs={"k": 4})
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", max_output_tokens=token_limit, temperature=0.0)

    qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True)

    query = "Recommend 3 top-rated products in beauty category with a short one-line reason each."
    print("Querying LLM: ", query)
    res = qa({"query": query})
    answer = res.get("result") or res.get("answer") or str(res)
    print("\n=== Answer ===\n")
    print(answer)
    print("\n=== Sources ===\n")
    for sd in res.get("source_documents", [])[:4]:
        print(sd.page_content[:400])
        print(sd.metadata)
        print("---")


if __name__ == "__main__":
    main()
