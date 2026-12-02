
from pathlib import Path
import re
import json
import tiktoken

INPUT_FILE = Path("output/extracted_text.txt")
OUTPUT_FILE = Path("output/chunks.jsonl")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

encoding = tiktoken.get_encoding("cl100k_base")


def count_tokens(text):
    return len(encoding.encode(text))


def split_into_chunks(text, page_number):
    tokens = encoding.encode(text)
    chunks = []

    start = 0

    while start < len(tokens):
        end = min(start + CHUNK_SIZE, len(tokens))

        chunk_tokens = tokens[start:end]
        chunk_text = encoding.decode(chunk_tokens).strip()

        if chunk_text:
            chunks.append({
                "page": page_number,
                "text": chunk_text,
                "token_count": len(chunk_tokens)
            })

        if end == len(tokens):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"File not found: {INPUT_FILE}")

    document = INPUT_FILE.read_text(encoding="utf-8")

    # Separate text using page markers from the extraction stage
    pages = re.split(r"--- Page (\d+) ---", document)

    all_chunks = []
    chunk_id = 1

    for index in range(1, len(pages), 2):
        page_number = int(pages[index])
        page_text = pages[index + 1].strip()

        if not page_text:
            continue

        page_chunks = split_into_chunks(page_text, page_number)

        for chunk in page_chunks:
            chunk["chunk_id"] = chunk_id
            all_chunks.append(chunk)
            chunk_id += 1

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    total_tokens = sum(c["token_count"] for c in all_chunks)

    print("\n========== CHUNKING REPORT ==========")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Total tokens: {total_tokens:,}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Overlap: {CHUNK_OVERLAP}")
    print(f"Output: {OUTPUT_FILE}")
    print("=====================================")


if __name__ == "__main__":
    main()
