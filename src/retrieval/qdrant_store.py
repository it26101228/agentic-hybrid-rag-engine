import sys
from pathlib import Path

from qdrant_client import QdrantClient, models

# 1. Path setup so we can cleanly import EMBEDDER (from vector_search) and loader
RETRIEVAL_DIR = Path(__file__).resolve().parent
SRC_DIR = RETRIEVAL_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
INGESTION_DIR = SRC_DIR / "ingestion"

for folder in (PROJECT_ROOT, RETRIEVAL_DIR, INGESTION_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from loader import load_and_chunk_file  # type: ignore  # noqa: E402
from vector_search import EMBEDDER  # type: ignore  # noqa: E402

# 2. Core constants (reusable defaults)
DEFAULT_QDRANT_PATH = PROJECT_ROOT / "data" / "qdrant_db"
DEFAULT_COLLECTION_NAME = "shop_policies"
VECTOR_SIZE = 384  # BAAI/bge-small-en-v1.5 output dimension


def get_qdrant_client(db_path: Path | str = DEFAULT_QDRANT_PATH) -> QdrantClient:
    """
    Opens a local disk-persisted QdrantClient at db_path.
    Ensures the target directory exists before initializing.
    """
    target_path = Path(db_path)
    target_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(target_path))


def sync_chunks_to_qdrant(
    client: QdrantClient,
    chunks: list[dict],
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> int:
    """
    Creates the collection if missing, embeds all chunk texts in one batch,
    and upserts them as PointStruct records into Qdrant.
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

    texts = [card["text"] for card in chunks]
    vectors = [vec.tolist() for vec in EMBEDDER.embed(texts)]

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
    raise NotImplementedError("Fill in sync_chunks_to_qdrant")


def search_qdrant(
    client: QdrantClient,
    query: str,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = 2,
    min_score: float = 0.58,
) -> list[dict]:
    """
    Embeds ONLY the customer query and searches the persistent Qdrant collection.
    Returns cards matching vector_search.py's exact schema (including 'semantic_score').
    """
    if not query or not query.strip():
        raise ValueError("Error: query cannot be empty.")
    if top_k <= 0:
        raise ValueError("Error: top_k must be greater than 0.")

    query_vec = [vec.tolist() for vec in EMBEDDER.embed([query.strip()])][0]

    hits = client.query_points(
        collection_name=collection_name,
        query=query_vec,
        limit=top_k,
        score_threshold=min_score,
        with_payload=True,
    ).points

    results = []
    for hit in hits:
        card = dict(hit.payload or {})
        card["semantic_score"] = round(hit.score, 4)
        results.append(card)

    return results


if __name__ == "__main__":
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
    pass