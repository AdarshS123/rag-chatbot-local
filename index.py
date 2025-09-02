import os, glob
from typing import List, Dict
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from utils import (
    read_pdf, read_url, read_txt, read_docx, read_md, read_html_file,
    read_csv_file, read_json_file, chunk_text, save_json
)

DATA_DIR = "data"
STORE_DIR = "vectorstore"
MAPPING_PATH = os.path.join(STORE_DIR, "mapping.json")
INDEX_PATH = os.path.join(STORE_DIR, "faiss.index")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def collect_documents() -> List[Dict]:
    docs: List[Dict] = []

    # Supported file types
    exts = ["**/*.pdf", "**/*.txt", "**/*.docx", "**/*.md", "**/*.html", "**/*.htm", "**/*.csv", "**/*.json"]
    files = []
    for pattern in exts:
        files.extend(glob.glob(os.path.join(DATA_DIR, pattern), recursive=True))

    for path in files:
        try:
            ext = os.path.splitext(path)[1].lower()
            if ext == ".pdf":
                text = read_pdf(path)
            elif ext == ".docx":
                text = read_docx(path)
            elif ext in [".txt"]:
                text = read_txt(path)
            elif ext in [".md"]:
                text = read_md(path)
            elif ext in [".html", ".htm"]:
                text = read_html_file(path)
            elif ext == ".csv":
                text = read_csv_file(path)
            elif ext == ".json":
                text = read_json_file(path)
            else:
                print(f"[skip] {path} (unsupported)")
                continue

            for c in chunk_text(text):
                docs.append({"source": os.path.relpath(path), "text": c})
        except Exception as e:
            print(f"[warn] failed {path}: {e}")

    # Optional: URLs in data/urls.txt
    urls_txt = os.path.join(DATA_DIR, "urls.txt")
    if os.path.exists(urls_txt):
        with open(urls_txt, "r", encoding="utf-8") as f:
            urls = [u.strip() for u in f if u.strip()]
        for url in urls:
            try:
                text = read_url(url)
                for c in chunk_text(text):
                    docs.append({"source": url, "text": c})
            except Exception as e:
                print(f"[warn] failed {url}: {e}")

    return docs

def main():
    os.makedirs(STORE_DIR, exist_ok=True)
    model = SentenceTransformer(MODEL_NAME)
    docs = collect_documents()
    texts = [d["text"] for d in docs]

    print(f"Chunks: {len(texts)}")
    if not texts:
        print("No documents found. Add PDFs to the data/ folder and rerun.")
        return

    embeddings = model.encode(
        texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    save_json(MAPPING_PATH, {"model": MODEL_NAME, "docs": docs})
    print("✅ Index built:", INDEX_PATH, "and mapping:", MAPPING_PATH)

if __name__ == "__main__":
    main()
