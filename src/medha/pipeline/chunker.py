from collections import defaultdict
from pathlib import Path

from medha.pipeline.identity import make_id
from medha.pipeline.models import Chunk, Graph, GraphNode

_SKIP_KINDS = {"workspace", "repository", "file", "import"}


def _chunk_id_for(node: GraphNode) -> str:
    return make_id(f"chunk:{node.key}")


def extract_chunks(graph: Graph, root_path: Path) -> list[Chunk]:
    """Slice source-backed text chunks for each non-import, non-container node."""
    nodes_by_path: dict[str, list[GraphNode]] = defaultdict(list)
    for node in graph.nodes:
        if node.kind in _SKIP_KINDS or node.file_path is None:
            continue
        nodes_by_path[node.file_path].append(node)

    chunks: list[Chunk] = []
    for rel_path, path_nodes in nodes_by_path.items():
        file_path = root_path / rel_path
        try:
            lines = file_path.read_text(encoding="utf-8").splitlines(keepends=True)
        except OSError:
            continue

        for node in path_nodes:
            if node.start_line is not None and node.end_line is not None:
                text = "".join(lines[node.start_line - 1 : node.end_line])
            else:
                text = "".join(lines)
            if not text.strip():
                continue

            chunks.append(Chunk(
                chunk_id=_chunk_id_for(node),
                node_id=node.id,
                workspace_id=node.workspace_id,
                repository_id=node.repository_id,
                file_path=node.file_path,
                kind=node.kind,
                language=node.language,
                name=node.name,
                qualified_name=node.qualified_name,
                start_line=node.start_line,
                end_line=node.end_line,
                text=text,
                extractor=node.extractor,
                extracted_at=node.extracted_at,
                source_commit_hash=node.source_commit_hash,
                confidence=node.confidence,
            ))

    return chunks
