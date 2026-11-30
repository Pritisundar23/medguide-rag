import re
import json
import fitz  # PyMuPDF
from pathlib import Path
from collections import Counter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

from app.config import (RAW_DIR, CHROMA_DIR, COLLECTION, EMB_MODEL,
                        CHUNK_SIZE, CHUNK_OVERLAP, CHUNKS_FILE, MIN_PAGE_CHARS)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)

def parse_filename(name: str) -> dict:
    """WHO_TB_module4_DSTB_treatment_2022.pdf -> org=WHO, year=2022"""
    stem = Path(name).stem
    org = stem.split("_")[0]
    year = re.search(r"(19|20)\d{2}", stem)
    return {"org": org, "year": int(year.group()) if year else 0}

def clean_text(text: str) -> str:
    text = re.sub(r"-\n(\w)", r"\1", text)      # fix words split across lines
    text = re.sub(r"\n{3,}", "\n\n", text)      # collapse blank lines
    text = re.sub(r"[ \t]+", " ", text)         # collapse spaces
    return text.strip()

def find_repeated_lines(doc, threshold=0.4):
    """Detect headers/footers: short lines that repeat on many pages."""
    counter = Counter()
    for page in doc:
        lines = {l.strip() for l in page.get_text().split("\n") if 3 < len(l.strip()) < 80}
        counter.update(lines)
    limit = max(3, int(len(doc) * threshold))
    return {line for line, n in counter.items() if n >= limit}

def load_pdfs(folder=RAW_DIR):
    chunks = []
    pdfs = sorted(Path(folder).glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {folder}. Check the folder and file name.")
        return chunks
    for pdf in pdfs:
        doc = fitz.open(pdf)
        meta_doc = parse_filename(pdf.name)
        junk = find_repeated_lines(doc)
        kept = 0
        for page_no, page in enumerate(doc, start=1):
            lines = [l for l in page.get_text().split("\n") if l.strip() not in junk]
            text = clean_text("\n".join(lines))
            if len(text) < MIN_PAGE_CHARS:   # skip blank / image-only pages
                continue
            for i, piece in enumerate(splitter.split_text(text)):
                chunks.append({
                    "id": f"{pdf.stem}_p{page_no}_c{i}",
                    "text": piece,
                    "meta": {"source": pdf.name, "page": page_no, **meta_doc},
                })
                kept += 1
        print(f"{pdf.name}: {len(doc)} pages -> {kept} chunks")
    return chunks

def build_index(chunks):
    if not chunks:
        return
    Path(CHUNKS_FILE).parent.mkdir(exist_ok=True)
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

    model = SentenceTransformer(EMB_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION)   # rebuild from scratch each run
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    B = 500
    for i in range(0, len(chunks), B):
        batch = chunks[i:i + B]
        texts = [c["text"] for c in batch]
        embs = model.encode(texts, batch_size=32, normalize_embeddings=True,
                            show_progress_bar=True)
        col.add(ids=[c["id"] for c in batch], documents=texts,
                embeddings=embs.tolist(), metadatas=[c["meta"] for c in batch])
    print(f"\nDone. Indexed {len(chunks)} chunks.")

if __name__ == "__main__":
    build_index(load_pdfs())