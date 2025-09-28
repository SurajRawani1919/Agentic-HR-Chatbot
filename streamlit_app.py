# streamlit_app.py
import os
import json
import datetime
import requests
import numpy as np
import faiss
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

import streamlit as st

# -------------------------
# Load API keys
# -------------------------
load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
ABSTRACT_KEY = os.getenv("ABSTRACT_API_KEY")

if not GEMINI_KEY:
    st.error("❌ Missing GEMINI_API_KEY in .env")
    st.stop()
if not ABSTRACT_KEY:
    st.error("❌ Missing ABSTRACT_API_KEY in .env")
    st.stop()

client = genai.Client(api_key=GEMINI_KEY)

# -------------------------
# Config
# -------------------------
GEN_MODEL = "models/gemini-flash-latest"
EMB_MODEL = "models/text-embedding-004"

PROJECT_ROOT = Path(__file__).parent
PDF_PATH = PROJECT_ROOT / "hr_policies.pdf"
FAISS_INDEX_FILE = PROJECT_ROOT / "faiss_index.bin"
META_FILE = PROJECT_ROOT / "faiss_meta.json"
LOCAL_EMBEDDER_NAME = "all-MiniLM-L6-v2"

TOP_K = 4
BATCH = 16

# -------------------------
# Local embedding fallback
# -------------------------
_local_embedder = None
def _init_local_embedder():
    global _local_embedder
    if _local_embedder is not None:
        return _local_embedder
    from sentence_transformers import SentenceTransformer
    _local_embedder = SentenceTransformer(LOCAL_EMBEDDER_NAME)
    return _local_embedder

def create_embeddings(model: str, inputs: list):
    try:
        if hasattr(client, "embeddings"):
            return client.embeddings.create(model=model, input=inputs)
    except Exception:
        pass
    try:
        if hasattr(genai, "embeddings"):
            return genai.embeddings.create(model=model, input=inputs)
    except Exception:
        pass
    embedder = _init_local_embedder()
    vectors = embedder.encode(inputs, convert_to_numpy=True, show_progress_bar=False)
    return {"data": [{"embedding": vec.tolist()} for vec in vectors]}

# -------------------------
# Index building
# -------------------------
def build_index_from_pdf(pdf_path, index_path, meta_path):
    reader = PdfReader(str(pdf_path))
    chunks = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        for j in range(0, len(text), 1000):
            chunk = text[j:j+1000].strip()
            if chunk:
                chunks.append({"text": chunk, "page": i+1})

    vectors, metas = [], []
    for i in range(0, len(chunks), BATCH):
        batch = [c["text"] for c in chunks[i:i+BATCH]]
        resp = create_embeddings(EMB_MODEL, batch)
        items = getattr(resp, "data", resp.get("data", []))
        for k, item in enumerate(items):
            vec = item.get("embedding")
            vectors.append(np.array(vec, dtype="float32"))
            metas.append({"text": chunks[i+k]["text"], "page": chunks[i+k]["page"]})

    mat = np.vstack(vectors).astype("float32")
    d = mat.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(mat)
    faiss.write_index(index, str(index_path))
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metas, f, ensure_ascii=False, indent=2)

if not FAISS_INDEX_FILE.exists() or not META_FILE.exists():
    if not PDF_PATH.exists():
        st.error("❌ hr_policies.pdf missing. Place it in the project root.")
        st.stop()
    build_index_from_pdf(PDF_PATH, FAISS_INDEX_FILE, META_FILE)

index = faiss.read_index(str(FAISS_INDEX_FILE))
with open(META_FILE, "r", encoding="utf-8") as f:
    metas = json.load(f)

# -------------------------
# Helpers
# -------------------------
def embed_text(text: str):
    resp = create_embeddings(EMB_MODEL, [text])
    items = getattr(resp, "data", resp.get("data", []))
    return np.array(items[0]["embedding"], dtype="float32")

def retrieve_top_k(query, k=TOP_K):
    qv = embed_text(query).reshape(1, -1)
    D, I = index.search(qv, k)
    return [metas[i] for i in I[0] if 0 <= i < len(metas)]

def synthesize_from_retrieved(query, retrieved):
    excerpts = "\n\n---\n\n".join([f"Page {d['page']}:\n{d['text']}" for d in retrieved])
    system = (
        "You are an expert HR assistant. Use ONLY the provided policy excerpts. "
        "If answer not found, say you don't know. Cite page numbers."
    )
    user_prompt = f"{system}\n\nExcerpts:\n{excerpts}\n\nUser: {query}"
    resp = client.models.generate_content(model=GEN_MODEL, contents=user_prompt)
    return getattr(resp, "text", str(resp))

def holiday_checker(text):
    import re
    m = re.search(r"(\d{4}-\d{2}-\d{2})", text)
    if m:
        dt = datetime.date.fromisoformat(m.group(1))
    else:
        dt = datetime.date.today()

    txt = text.lower()
    if "us" in txt: country = "US"
    elif "uk" in txt: country = "GB"
    else: country = "IN"

    url = (
        f"https://holidays.abstractapi.com/v1/"
        f"?api_key={ABSTRACT_KEY}&country={country}"
        f"&year={dt.year}&month={dt.month}&day={dt.day}"
    )
    r = requests.get(url, timeout=8)
    try:
        data = r.json()
        if isinstance(data, list) and len(data) > 0:
            return f"Yes — {data[0].get('name')} is a holiday in {country} on {dt}."
        return f"No public holiday found on {dt} for {country}."
    except Exception as e:
        return f"Holiday lookup failed: {e}"

def direct_answer(query):
    prompt = f"Answer briefly as an HR assistant:\n{query}"
    resp = client.models.generate_content(model=GEN_MODEL, contents=prompt)
    return getattr(resp, "text", str(resp))

def decide_tool(query):
    planner = (
        "Choose POLICY, HOLIDAY, or DIRECT.\n\n"
        "POLICY -> HR docs\nHOLIDAY -> check public holiday\nDIRECT -> general"
        f"\n\nUser: {query}"
    )
    resp = client.models.generate_content(model=GEN_MODEL, contents=planner)
    text = getattr(resp, "text", "").upper()
    if "HOLIDAY" in text: return "HOLIDAY"
    if "POLICY" in text: return "POLICY"
    return "DIRECT"

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Agentic HR Chatbot", page_icon="🤖", layout="centered")
st.title("🤖 Agentic HR Chatbot")
st.caption("Powered by Gemini + FAISS + AbstractAPI")

if "history" not in st.session_state:
    st.session_state.history = []

q = st.chat_input("Ask an HR question...")
if q:
    choice = decide_tool(q)
    if choice == "POLICY":
        retrieved = retrieve_top_k(q)
        answer = synthesize_from_retrieved(q, retrieved)
    elif choice == "HOLIDAY":
        answer = holiday_checker(q)
    else:
        answer = direct_answer(q)

    st.session_state.history.append({"user": q, "bot": answer})

for msg in st.session_state.history:
    st.chat_message("user").write(msg["user"])
    st.chat_message("assistant").write(msg["bot"])
