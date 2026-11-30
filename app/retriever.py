from sentence_transformers import SentenceTransformer
import chromadb
from app.config import EMB_MODEL, CHROMA_DIR, COLLECTION

_embedder = SentenceTransformer(EMB_MODEL)
_col = chromadb.PersistentClient(path=CHROMA_DIR).get_collection(COLLECTION)

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

def retrieve(query: str, k: int = 5):
    emb = _embedder.encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
    res = _col.query(query_embeddings=[emb], n_results=k)
    return [
        {"text": d, "meta": m, "distance": dist}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]

if __name__ == "__main__":
    q = "What is the 4-month regimen for drug-susceptible TB?"
    for r in retrieve(q):
        print(f"\n[{r['meta']['source']} p.{r['meta']['page']}] dist={r['distance']:.3f}")
        print(r["text"][:300])