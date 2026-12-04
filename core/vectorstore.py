"""
vectorstore.py  --  Chunks banana, embeddings banana, ChromaDB mein save/search karna.

Teen simple cheezein yaad rakho:
  1. CHUNK     = document ka chhota tukda (~1000 characters)
  2. EMBEDDING = us tukde ka "numbers wala roop" (taaki matlab se dhoondh sakein)
  3. ChromaDB  = jahan ye chunks + numbers save hote hain (folder: chroma_db/)
"""
from contextvars import ContextVar
from functools import lru_cache

import chromadb
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000      # ek chunk mein lagbhag itne characters
CHUNK_OVERLAP = 150    # agle chunk mein pichle chunk ke itne characters dobara aate hain
COLLECTION_NAME = "documind"
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"  # Hindi + English dono samajhta hai

_current_collection: ContextVar[str] = ContextVar("documind_collection", default=COLLECTION_NAME)


def set_collection(name: str):
    """Set the active collection name for the current session."""
    _current_collection.set(name)


@lru_cache(maxsize=1)
def _make_embedder():
    """Embedding model (local chalta hai, API key nahi chahiye). Pehli baar ~450 MB download hota hai."""
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)


@lru_cache(maxsize=1)
def _get_client():
    """In-memory ChromaDB client so documents do not persist across runs."""
    return chromadb.EphemeralClient()


def _get_collection():
    """Get or create the collection for the active session."""
    return _get_client().get_or_create_collection(
        name=_current_collection.get(), embedding_function=_make_embedder()
    )


# ---------------------------------------------------------------- INDEXING (save karna)

def add_document(pages: list[dict]) -> int:
    """
    loader.py se mili pages ko chunks mein todke ChromaDB mein save karo.
    Wapas: kitne chunks bane.
    """
    if not pages:
        return 0

    source = pages[0]["source"]
    collection = _get_collection()

    # Agar same naam ki file pehle upload ho chuki hai to purane chunks hata do (duplicate na bane)
    collection.delete(where={"source": source})

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    texts, metadatas, ids = [], [], []
    n = 0
    for page in pages:
        # Har page ko alag todte hain, taaki chunk ka page number sahi rahe
        for piece in splitter.split_text(page["text"]):
            texts.append(piece)
            # ChromaDB metadata mein None allow nahi hai, isliye "page nahi hai" = 0
            metadatas.append({"source": source, "page": page["page"] or 0, "n": n})
            ids.append(f"{source}-{n}")
            n += 1

    # Chhote batches mein daalte hain
    for i in range(0, len(texts), 100):
        collection.add(
            documents=texts[i:i + 100],
            metadatas=metadatas[i:i + 100],
            ids=ids[i:i + 100],
        )
    return len(texts)


# ---------------------------------------------------------------- SEARCH (dhoondhna)

def search(question: str, files: list[str] | None = None, k: int = 5) -> list[dict]:
    """
    Sawaal se sabse milte k chunks dhoondho.
    files = sirf in files mein dhoondho (document filter). None = sab files mein.
    """
    collection = _get_collection()
    if collection.count() == 0:
        return []

    where = {"source": {"$in": files}} if files else None
    result = collection.query(query_texts=[question], n_results=k, where=where)

    chunks = []
    for text, meta in zip(result["documents"][0], result["metadatas"][0]):
        chunks.append({"text": text, "source": meta["source"], "page": meta["page"] or None})
    return chunks


def get_chunks(source: str) -> list[dict]:
    """Ek file ke SAARE chunks, document ke order mein (summary / quiz ke liye)."""
    result = _get_collection().get(where={"source": source}, include=["documents", "metadatas"])
    rows = list(zip(result["documents"], result["metadatas"]))
    rows.sort(key=lambda r: r[1]["n"])
    return [{"text": t, "source": m["source"], "page": m["page"] or None} for t, m in rows]


# ---------------------------------------------------------------- HELPERS

def list_documents() -> list[str]:
    """Abhi tak index hui files ke naam."""
    name = _current_collection.get()
    client = _get_client()
    if not any(c.name == name for c in client.list_collections()):
        return []
    metas = _get_collection().get(include=["metadatas"])["metadatas"]
    return sorted({m["source"] for m in metas})


def clear_all():
    """Sab kuch hata do (sidebar ka 'Clear all documents' button)."""
    name = _current_collection.get()
    client = _get_client()
    if any(c.name == name for c in client.list_collections()):
        client.delete_collection(name)
