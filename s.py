
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# Configuration
MODEL_NAME = "BAAI/bge-small-en-v1.5"
DB_PATH = "vector_db"
COLLECTION_NAME = "company_documents"
TOP_K = 5

# BGE retrieval instruction for search queries
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def main():
    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    print("Connecting to vector database...")
    client = QdrantClient(path=DB_PATH)

    print("\n========== SEMANTIC SEARCH ==========")

    try:
        while True:
            question = input("\nEnter your question (or 'exit'): ").strip()

            if question.lower() == "exit":
                break

            if not question:
                print("Please enter a question.")
                continue

            # 1. Convert question into embedding
            query_vector = model.encode(
                QUERY_PREFIX + question,
                normalize_embeddings=True
            ).tolist()

            # 2. Search similar vectors
            results = client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector,
                limit=TOP_K,
                with_payload=True
            ).points

            # 3. Display retrieved passages
            print(f"\nTop {len(results)} relevant results:")

            if not results:
                print("No results found.")
                continue

            for rank, result in enumerate(results, start=1):
                payload = result.payload or {}

                print("\n" + "=" * 55)
                print(f"Result #{rank}")
                print(f"Chunk ID: {payload.get('chunk_id')}")
                print(f"Page: {payload.get('page')}")
                print(f"Similarity score: {result.score:.4f}")
                print("-" * 55)
                print(payload.get("text", "No text available"))

    finally:
        client.close()
        print("\nSearch session closed.")


if __name__ == "__main__":
    main()
