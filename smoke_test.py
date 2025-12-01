import os
import pandas as pd
import numpy as np


class DummyEmbeddings:
    """Simple embeddings that return random vectors. Fast, offline, deterministic with a seed."""
    def __init__(self, dim: int = 128, seed: int = 42):
        self.dim = dim
        self.rng = np.random.default_rng(seed)

    def embed_documents(self, texts):
        return [self.rng.random(self.dim).tolist() for _ in texts]

    def embed_query(self, text):
        return self.rng.random(self.dim).tolist()


def find_local_csv(base_dir):
    data_dir = os.path.join(base_dir, "E-Commerce_Participants_Data")
    if not os.path.isdir(data_dir):
        return None
    preferred = ["Train.csv", "train.csv", "Test.csv", "test.csv"]
    for p in preferred:
        path = os.path.join(data_dir, p)
        if os.path.exists(path):
            return path
    # fallback: largest csv
    csvs = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.lower().endswith('.csv')]
    if not csvs:
        return None
    return max(csvs, key=lambda x: os.path.getsize(x))


def csv_to_documents(df: pd.DataFrame):
    docs = []
    # pick a few text-like columns
    text_cols = [c for c in df.columns if df[c].dtype == object][:5]
    for idx, row in df.iterrows():
        parts = []
        for c in text_cols:
            val = row.get(c)
            if pd.notna(val):
                parts.append(f"{c}: {val}")
        content = "\n".join(parts) if parts else " | ".join(str(row[c]) for c in df.columns[:5])
        docs.append({"page_content": content, "metadata": {"row": int(idx)}})
    return docs


def main():
    base = os.path.dirname(__file__)
    csv_path = find_local_csv(base)
    if not csv_path:
        print("No local CSV found in E-Commerce_Participants_Data")
        return
    print("Using CSV:", csv_path)
    df = pd.read_csv(csv_path, low_memory=False)
    print("Rows:", len(df), "Columns:", list(df.columns)[:8])

    docs = csv_to_documents(df)
    # simple char-based chunking
    chunks = []
    for d in docs:
        text = d["page_content"]
        start = 0
        while start < len(text):
            chunk = text[start:start + 800]
            chunks.append({"page_content": chunk, "metadata": d["metadata"]})
            start += 700  # overlap of 100
    print("Total chunks:", len(chunks))

    emb = DummyEmbeddings(dim=128)
    texts = [c["page_content"] for c in chunks]
    vectors = np.array(emb.embed_documents(texts))

    def cosine_sim(a, b):
        a = np.array(a)
        b = np.array(b)
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
            return 0.0
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    query = "recommend a product with high rating"
    qvec = emb.embed_query(query)
    sims = [cosine_sim(qvec, v) for v in vectors]
    top_idx = np.argsort(sims)[-3:][::-1]
    print("Top results for query:\n")
    for rank, idx in enumerate(top_idx, 1):
        r = chunks[int(idx)]
        print(f"Result {rank} - score={sims[int(idx)]:.4f}")
        print(r["page_content"][:400])
        print("metadata:", r["metadata"]) 
        print("---")


if __name__ == '__main__':
    main()
