# E‑commerce RAG Chatbot (Streamlit + LangChain + Gemini)

This project is a Streamlit-based Retrieval-Augmented-Generation (RAG) chatbot for E‑commerce catalogs. It accepts a Kaggle ZIP dataset (CSV inside ZIP), indexes product rows into a vector store (Chroma or FAISS), and uses Google Gemini via LangChain for short, token-limited answers.

## Quick start (local)

1. Create and activate virtual environment

Windows (PowerShell):

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

macOS / Linux (bash):

```bash
python -m venv venv
source venv/bin/activate
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root (or use Streamlit secrets during deployment)

```
GOOGLE_API_KEY=your_api_key_here
TOKEN_LIMIT=70
```

4. Run the app

```bash
streamlit run app.py
```

## How it works

- Upload a Kaggle ZIP containing product CSV files via the uploader.
- The app auto-extracts the ZIP, picks the largest CSV, loads it into a pandas DataFrame and converts rows to LangChain Documents.
- Documents are chunked and indexed with Chroma (persistent) or FAISS (in-memory).
- The chatbot uses `ChatGoogleGenerativeAI` (Gemini) with `max_output_tokens` set from `TOKEN_LIMIT` (50–70).

## Deployment notes

- For Streamlit Community Cloud, add your API key to `st.secrets` (or use the `.streamlit/secrets.toml` file). Do not hardcode keys.
- The app reads `GOOGLE_API_KEY` from `.env` or `st.secrets`.

## Files created

- `app.py` — main Streamlit app
- `requirements.txt` — dependencies
- `.env.example` — example environment file

If you want, I can also create a `Procfile` or a GitHub Actions workflow for automatic deploys.
