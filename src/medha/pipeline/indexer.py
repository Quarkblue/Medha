from pathlib import Path

from medha.pipeline.chunker import extract_chunks
from medha.pipeline.embedder import Embedder
from medha.pipeline.graph_builder import build_python_graph
from medha.pipeline.models import Chunk, IndexResult
from medha.storage.graph_store import FalkorGraphStore
from medha.storage.vector_store import VectorStore


class Indexer:
    """Deterministic knowledge-extraction pipeline for a repository.

    Today: AST graph -> source chunks -> local vector embeddings.
    Future deterministic phases (tree-sitter, docstring parsing, OpenAPI/k8s
    manifest extraction, git-history snapshots) plug in as additional steps.

    Note: LLM-derived enrichments (summaries, inferred cross-service relations,
    generated documentation) are NOT done here. Those flow into the graph from
    external agent harnesses via MCP write tools, tagged with provenance.
    """

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        graph_store: FalkorGraphStore | None = None,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.graph_store = graph_store

    def index_python_repository(
        self,
        workspace_id: str,
        repo_id: str,
        root_path: Path,
        target_path: Path,
        graph_output_path: Path,
        exclude_globs: list[str] | None = None,
        respect_gitignore: bool = True,
    ) -> IndexResult:
        graph = build_python_graph(
            workspace_id=workspace_id, repository_id=repo_id,
            root_path=root_path, target_path=target_path,
            exclude_globs=exclude_globs, respect_gitignore=respect_gitignore,
        )
        graph_output_path.parent.mkdir(parents=True, exist_ok=True)
        graph_output_path.write_text(graph.model_dump_json(indent=2), encoding="utf-8")

        if self.graph_store is not None:
            self.graph_store.replace_repository(graph)

        chunks = extract_chunks(graph, root_path)
        self._upsert_chunks(repo_id, chunks)

        return IndexResult(
            workspace_id=workspace_id,
            repository_id=repo_id,
            node_count=len(graph.nodes),
            edge_count=len(graph.edges),
            chunk_count=len(chunks),
        )

    def _upsert_chunks(self, repo_id: str, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = self.embedder.embed([c.text for c in chunks])
        records = [
            {
                **chunk.model_dump(),
                "start_line": chunk.start_line or 0,
                "end_line": chunk.end_line or 0,
                "vector": vector,
            }
            for chunk, vector in zip(chunks, vectors)
        ]
        self.vector_store.upsert(repo_id, records)
