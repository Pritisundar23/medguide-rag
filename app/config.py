import os
from dotenv import load_dotenv

load_dotenv()

RAW_DIR = "data/raw"
CHROMA_DIR = "chroma_db"
COLLECTION = "medguide"
CHUNKS_FILE = "data/chunks.json"

EMB_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
MIN_PAGE_CHARS = 80

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")