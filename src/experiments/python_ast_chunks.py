import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


_NODES_TO_SKIP = ("repository", "import")

def extract_chunks(graph: dict[str, Any], root_path: Path) -> list[dict[str, Any]]:
    nodes = graph["nodes"]

    nodes_by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        if node["kind"] in _NODES_TO_SKIP:
            continue
        if node["path"] is None:
            continue
        nodes_by_path[node["path"]].append(node)

    chunks: list[dict[str, Any]] = []

    for path_str, path_nodes in nodes_by_path.items():
        file_path = Path(path_str)
        if not file_path.is_absolute():
            file_path = root_path / file_path

        try:
            lines = file_path.read_text(encoding="utf-8").splitlines(keepends=True)
        except OSError as e:
            print(f"[warn] could not read {file_path}: {e}", file=sys.stderr)
            continue

        for node in path_nodes:
            start_line: int | None = node.get("start_line")
            end_line: int | None = node.get("end_line")

            if start_line is not None and end_line is not None:
                text = "".join(lines[start_line - 1 : end_line])
            else:
                text = "".join(lines)
                
            if text.strip() == "":
                continue

            chunks.append({
                "chunk_id": f"chunk:{node['id']}",
                "source_node_id": node["id"],
                "kind": node["kind"],
                "name": node["name"],
                "qualified_name": node.get("metadata", {}).get("qualified_name", node["name"]),
                "repository_id": graph["repository_id"],
                "path": node["path"],
                "start_line": start_line,
                "end_line": end_line,
                "text": text,
            })

    return chunks


def main() -> None:
    graph = json.loads(sys.stdin.read())
    root_path = Path(graph["root_path"])
    chunks = extract_chunks(graph, root_path)
    print(json.dumps(chunks, indent=2))


if __name__ == "__main__":
    main()
