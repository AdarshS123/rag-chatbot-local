import os, requests
import numpy as np
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from utils import load_json

load_dotenv()

STORE_DIR = "vectorstore"
INDEX_PATH = os.path.join(STORE_DIR, "faiss.index")
MAPPING_PATH = os.path.join(STORE_DIR, "mapping.json")

# --- LLM choices ---
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_HOST  = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # optional
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

@st.cache_resource(show_spinner=False)
def load_store_and_model():
    if not (os.path.exists(INDEX_PATH) and os.path.exists(MAPPING_PATH)):
        st.error("Vector index not found. Run `python index.py` first.")
        st.stop()
    mapping = load_json(MAPPING_PATH)
    sbert = SentenceTransformer(mapping["model"])
    index = faiss.read_index(INDEX_PATH)
    return sbert, index, mapping["docs"]

def embed_query(model, q: str):
    v = model.encode([q], normalize_embeddings=True)[0].astype("float32")
    return v.reshape(1, -1)

def search(model, index, docs, q: str, k=5):
    qv = embed_query(model, q)
    D, I = index.search(qv, k)
    hits = []
    for score, idx in zip(D[0], I[0]):
        if idx == -1: 
            continue
        item = docs[idx]
        hits.append({"score": float(score), "text": item["text"], "source": item["source"], "id": int(idx)})
    return hits

def format_context(hits):
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(f"[{i}] Source: {h['source']}\n{h['text']}\n")
    return "\n\n".join(blocks)

def call_ollama(model: str, prompt: str) -> str:
    url = f"{OLLAMA_HOST}/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role":"system","content":"You are a helpful RAG assistant. Answer using the provided context. If unsure, say you don't know."},
            {"role":"user","content": prompt}
        ],
        "stream": False
    }
    r = requests.post(url, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    return data.get("message", {}).get("content", "")

def call_openai(model: str, prompt: str) -> str:
    import openai
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set")
    client = openai.OpenAI(api_key=OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role":"system","content":"You are a helpful RAG assistant. Answer using the provided context. If unsure, say you don't know."},
            {"role":"user","content": prompt}
        ],
        temperature=0.2
    )
    return resp.choices[0].message.content

st.set_page_config(page_title="RAG Chatbot", page_icon="🧠", layout="wide")
st.title("🧠 RAG Chatbot (Local & Free)")

with st.sidebar:
    st.markdown("### Settings")
    provider = st.radio("LLM Provider", ["Ollama (local)","OpenAI (optional)"], index=0)
    top_k = st.slider("Top-K Chunks", 3, 10, 5)
    st.markdown("---")
    st.caption("Put PDFs in `data/` and run `python index.py` to rebuild the index.")

sbert, index, docs = load_store_and_model()
query = st.text_input("Ask a question about your documents…")

if query:
    with st.spinner("Retrieving context…"):
        hits = search(sbert, index, docs, query, k=top_k)
        context = format_context(hits)

    prompt = f"""Answer the user question using ONLY the context below.
If the context is insufficient, say you don't know.

# Question
{query}

# Context
{context}

When useful, cite sources like [1], [2] using the bracket numbers above.
"""

    with st.spinner("Thinking with LLM…"):
        try:
            if provider.startswith("Ollama"):
                answer = call_ollama(OLLAMA_MODEL, prompt)
            else:
                answer = call_openai(OPENAI_MODEL, prompt)
        except Exception as e:
            st.error(f"LLM error: {e}")
            answer = ""

    col1, col2 = st.columns([2,1])
    with col1:
        st.subheader("Answer")
        st.write(answer or "_(No answer)_")
    with col2:
        st.subheader("Top Sources")
        for i, h in enumerate(hits, 1):
            st.markdown(f"**[{i}]** {h['source']}  \nScore: {h['score']:.3f}")
