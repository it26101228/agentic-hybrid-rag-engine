import os
import sys
from pathlib import Path

from qdrant_client import QdrantClient, models

# 1. Path setup so we can cleanly import loader (and local vector_search when needed)
RETRIEVAL_DIR = Path(__file__).resolve().parent
SRC_DIR = RETRIEVAL_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
INGESTION_DIR = SRC_DIR / "ingestion"

for folder in (PROJECT_ROOT, RETRIEVAL_DIR, INGESTION_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from loader import load_and_chunk_file  # type: ignore

# 2. Core constants (reusable defaults)
DEFAULT_QDRANT_PATH = PROJECT_ROOT / "data" / "qdrant_db"
DEFAULT_COLLECTION_NAME = "shop_policies"
VECTOR_SIZE = 384  # Matches both local BAAI/bge-small-en-v1.5 and cloud all-minilm-l6-v2
CLOUD_EMBED_MODEL = "sentence-transformers/all-minilm-l6-v2"
LOCAL_MIN_SCORE = 0.58
CLOUD_MIN_SCORE = 0.28


def _load_env_defaults() -> None:
    """Loads .env variables without overwriting existing shell/cloud environment variables."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists() and env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            clean_line = line.strip()
            if clean_line and not clean_line.startswith("#") and "=" in clean_line:
                key, value = clean_line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_qdrant_mode() -> str:
    """Returns the active Qdrant mode ('local' or 'cloud')."""
    _load_env_defaults()
    mode = os.getenv("QDRANT_MODE", "local").strip().lower()
    if mode not in ("local", "cloud"):
        raise ValueError(f"Error: Invalid QDRANT_MODE '{mode}'. Use 'local' or 'cloud'.")
    return mode


def _get_local_embedder():
    """Lazy-imports fastembed EMBEDDER only in local mode to keep cloud RAM under 512 MB."""
    from vector_search import EMBEDDER  # type: ignore

    return EMBEDDER


def get_qdrant_client(db_path: Path | str = DEFAULT_QDRANT_PATH) -> QdrantClient:
    """
    Opens either:
    - Qdrant Cloud client with Cloud Inference enabled (when QDRANT_MODE=cloud)
    - Local disk-persisted QdrantClient at db_path (when QDRANT_MODE=local)
    """
    mode = get_qdrant_mode()
    if mode == "cloud":
        qdrant_url = os.getenv("QDRANT_URL", "").strip()
        qdrant_api_key = os.getenv("QDRANT_API_KEY", "").strip()
        if not qdrant_url or not qdrant_api_key:
            raise ValueError(
                "Error: QDRANT_URL and QDRANT_API_KEY are required when QDRANT_MODE=cloud."
            )
        return QdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key,
            cloud_inference=True,
        )

    target_path = Path(db_path)
    target_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(target_path))


def sync_chunks_to_qdrant(
    client: QdrantClient,
    chunks: list[dict],
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> int:
    """
    Creates the collection if missing and upserts all chunks into Qdrant.
    Uses Qdrant Cloud Inference in 'cloud' mode, or local fastembed in 'local' mode.
    Returns the number of chunks synced.
    """
    if not chunks:
        raise ValueError("Error: chunks list cannot be empty.")
    if not collection_name or not collection_name.strip():
        raise ValueError("Error: collection_name cannot be empty.")

    if not client.collection_exists(collection_name=collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )

    if get_qdrant_mode() == "cloud":
        points = [
            models.PointStruct(
                id=int(card["chunk_id"]),
                vector=models.Document(
                    text=card["text"],
                    model=CLOUD_EMBED_MODEL,
                ),
                payload=dict(card),
            )
            for card in chunks
        ]
    else:
        embedder = _get_local_embedder()
        texts = [card["text"] for card in chunks]
        vectors = [vec.tolist() for vec in embedder.embed(texts)]
        points = [
            models.PointStruct(
                id=int(card["chunk_id"]),
                vector=vec,
                payload=dict(card),
            )
            for card, vec in zip(chunks, vectors)
        ]

    client.upsert(collection_name=collection_name, points=points)
    return len(points)


def search_qdrant(
    client: QdrantClient,
    query: str,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = 2,
    min_score: float | None = None,
) -> list[dict]:
    """
    Searches Qdrant using Cloud Inference ('cloud') or local fastembed ('local').
    Returns cards matching vector_search.py's exact schema (including 'semantic_score').
    """
    if not query or not query.strip():
        raise ValueError("Error: query cannot be empty.")
    if top_k <= 0:
        raise ValueError("Error: top_k must be greater than 0.")

    mode = get_qdrant_mode()
    effective_min_score = (
        min_score
        if min_score is not None
        else (CLOUD_MIN_SCORE if mode == "cloud" else LOCAL_MIN_SCORE)
    )

    clean_query = query.strip()
    if mode == "cloud":
        query_input: list[float] | models.Document = models.Document(
            text=clean_query,
            model=CLOUD_EMBED_MODEL,
        )
    else:
        embedder = _get_local_embedder()
        query_input = next(iter(embedder.embed([clean_query]))).tolist()

    hits = client.query_points(
        collection_name=collection_name,
        query=query_input,
        limit=top_k,
        score_threshold=effective_min_score,
        with_payload=True,
    ).points

    results = []
    for hit in hits:
        card = dict(hit.payload or {})
        card["semantic_score"] = round(hit.score, 4)
        results.append(card)

    return results


if __name__ == "__main__":
    print(f"=== QDRANT MODE: {get_qdrant_mode().upper()} ===")
    policy_file = PROJECT_ROOT / "data" / "shop_policies.txt"
    chunks = load_and_chunk_file(file_path=policy_file, chunk_size=25, overlap=5)

    client = get_qdrant_client()
    try:
        saved = sync_chunks_to_qdrant(client, chunks)
        print("Saved:", saved)
        total = client.count(collection_name=DEFAULT_COLLECTION_NAME).count
        print("Total inside Qdrant:", total)

        print("\n=== TEST 1: SEMANTIC SEARCH ===")
        for hit in search_qdrant(
            client, "My screen has tiny black dots that won't light up", top_k=2
        ):
            print(f"Card {hit['chunk_id']} | Score: {hit['semantic_score']} | {hit['text']}")

        print("\n=== TEST 2: BOUNCER CHECK ===")
        pizza_hits = search_qdrant(client, "pepperoni pizza restaurant menu", top_k=2)
        print("Pizza matches:", len(pizza_hits), "(Expected: 0)")
    finally:
        client.close()