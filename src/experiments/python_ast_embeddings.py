import argparse
import json
import sys
from typing import Any


def embed_chunks(chunks: list[dict[str, Any]], model_name: str) -> list[dict[str, Any]]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)

    for chunk, embedding in zip(chunks, embeddings):
        chunk["embedding"] = embedding.tolist()

    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed chunks using sentence-transformers")
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="Sentence-transformers model name")
    args = parser.parse_args()

    chunks = json.loads(sys.stdin.read())
    embedded = embed_chunks(chunks, args.model)
    print(json.dumps(embedded, indent=2))


if __name__ == "__main__":
    main()
