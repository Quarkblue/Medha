import argparse
import json
import math
from typing import Any


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def search(chunks: list[dict[str, Any]], query_embedding: list[float], top_k: int) -> list[dict[str, Any]]:
    scored = [
        (cosine_similarity(query_embedding, chunk["embedding"]), chunk)
        for chunk in chunks
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "score": round(score, 4),
            "kind": chunk["kind"],
            "name": chunk["name"],
            "qualified_name": chunk["qualified_name"],
            "path": chunk["path"],
            "start_line": chunk["start_line"],
            "end_line": chunk["end_line"],
            "text": chunk["text"][:300],
        }
        for score, chunk in scored[:top_k]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic search over embedded chunks")
    parser.add_argument("query", help="Natural language query")
    parser.add_argument("--chunks", default="chunks_with_embeddings.json", help="Path to embedded chunks JSON")
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="Sentence-transformers model name")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to return")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model)

    with open(args.chunks, encoding="utf-8") as f:
        chunks = json.load(f)

    query_embedding = model.encode(args.query).tolist()
    results = search(chunks, query_embedding, args.top_k)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
