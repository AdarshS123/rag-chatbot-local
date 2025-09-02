import os, re, json
from typing import List
from pypdf import PdfReader
from bs4 import BeautifulSoup
import requests

# NEW: extra imports
from docx import Document
import chardet
import pandas as pd
from markdown import markdown as md_to_html

# ---------- Readers ----------
def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    text = []
    for page in reader.pages:
        text.append(page.extract_text() or "")
    return "\n".join(text)

def read_url(url: str, timeout=20) -> str:
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "RAGBot/1.0"})
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    return re.sub(r"\n{2,}", "\n", text).strip()

def read_txt(path: str) -> str:
    # detect encoding so non-UTF8 files don’t break
    with open(path, "rb") as f:
        raw = f.read()
    enc = chardet.detect(raw)["encoding"] or "utf-8"
    return raw.decode(enc, errors="ignore")

def read_docx(path: str) -> str:
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)

def read_md(path: str) -> str:
    text = read_txt(path)
    # convert md -> html -> text (keeps headings/lists reasonably)
    html = md_to_html(text)
    soup = BeautifulSoup(html, "lxml")
    return soup.get_text(separator="\n")

def read_html_file(path: str) -> str:
    with open(path, "rb") as f:
        raw = f.read()
    enc = chardet.detect(raw)["encoding"] or "utf-8"
    soup = BeautifulSoup(raw.decode(enc, errors="ignore"), "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    return re.sub(r"\n{2,}", "\n", text).strip()

def read_csv_file(path: str, max_rows=30) -> str:
    # Summarize structure + sample rows so embeddings stay useful
    df = pd.read_csv(path, nrows=1000)  # cap for safety
    info = []
    info.append(f"CSV file: {os.path.basename(path)}")
    info.append(f"Shape: {df.shape[0]} rows x {df.shape[1]} cols")
    info.append("Columns & dtypes:")
    info.append(", ".join([f"{c}({str(t)})" for c, t in zip(df.columns, df.dtypes)]))
    sample = df.head(min(max_rows, len(df))).to_string(index=False)
    return "\n".join(info + ["\nSample rows:", sample])

def read_json_file(path: str, max_chars=20000) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        data = json.load(f)
    pretty = json.dumps(data, ensure_ascii=False, indent=2)
    if len(pretty) > max_chars:
        pretty = pretty[:max_chars] + "\n... [truncated]"
    return f"JSON file: {os.path.basename(path)}\n{pretty}"

# ---------- Chunking & helpers ----------
def chunk_text(text: str, chunk_size=500, overlap=100) -> List[str]:
    """
    ~500-word chunks with ~100-word overlap.
    Works fine for mixed content.
    """
    words = text.split()
    chunks = []
    i = 0
    step = max(1, chunk_size - overlap)
    while i < len(words):
        chunk = words[i:i+chunk_size]
        chunks.append(" ".join(chunk))
        i += step
    return chunks

def save_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)