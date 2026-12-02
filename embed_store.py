
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models


# Configuration
INPUT_FILE = Path("output/chunks.jsonl")
DB_PATH = "vector_db"
COLLECTION_NAME = "company_documents"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 32


def load_chunks():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing file: {INPUT_FILE}")

    chunks = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    if not chunks:
        raise ValueError("No chunks found.")

    for chunk in chunks:
        if not chunk.get("text", "").strip():
            raise ValueError(
                f"Empty text in chunk {chunk.get('chunk_id')}"
            )

    return chunks


def main():
    print("\n========== EMBEDDING PIPELINE ==========")

    # 1. Load chunks
    chunks = load_chunks()
    print(f"Loaded chunks: {len(chunks)}")

    # 2. Load embedding model
    print(f"\nLoading model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)
    vector_size = model.get_sentence_embedding_dimension()

    print(f"Model loaded. Dimensions: {vector_size}")

    # 3. Initialize persistent Qdrant database
    client = QdrantClient(path=DB_PATH)

    # Create collection if it doesn't exist
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE
            )
        )
        print("Qdrant collection created.")
    else:
        print("Existing Qdrant collection found.")

    # 4. Generate and store embeddings in batches
    total = len(chunks)

    for start in range(0, total, BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        texts = [chunk["text"] for chunk in batch]

        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        points = []

        for chunk, vector in zip(batch, vectors):
            points.append(
                models.PointStruct(
                    id=int(chunk["chunk_id"]),
                    vector=vector.tolist(),
                    payload={
                        "chunk_id": chunk["chunk_id"],
                        "page": chunk["page"],
                        "text": chunk["text"],
                        "token_count": chunk["token_count"]
                    }
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        processed = min(start + BATCH_SIZE, total)

        print(f"Processed: {processed}/{total}")

    # 5. Verify stored vectors
    info = client.get_collection(COLLECTION_NAME)

    print("\n========== STORAGE REPORT ==========")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Vectors stored: {info.points_count}")
    print(f"Vector dimensions: {vector_size}")
    print(f"Database location: {DB_PATH}")
    print("Status: Completed")
    print("===================================")

    client.close()


if __name__ == "__main__":
    main()
