from typing import Any

from pydantic import BaseModel, Field


class Provenance(BaseModel):
    extractor: str
    extracted_at: str
    source_commit_hash: str | None = None
    confidence: float = 1.0


class GraphNode(BaseModel):
    # Identity
    id: str
    key: str

    # Type
    kind: str
    language: str | None = None

    # Naming
    name: str
    qualified_name: str | None = None

    # Hierarchy / location
    workspace_id: str
    repository_id: str | None = None
    file_path: str | None = None
    parent_id: str | None = None

    # Source span
    start_line: int | None = None
    end_line: int | None = None

    # Provenance
    extractor: str
    extracted_at: str
    source_commit_hash: str | None = None
    confidence: float = 1.0

    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    id: str
    kind: str
    source: str
    target: str

    # Provenance
    extractor: str
    extracted_at: str
    source_commit_hash: str | None = None
    confidence: float = 1.0

    evidence_node_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Graph(BaseModel):
    schema_version: str = "0.2"
    workspace_id: str
    repository_id: str
    root_path: str
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)


class Chunk(BaseModel):
    chunk_id: str
    node_id: str

    # mirrored from node
    workspace_id: str
    repository_id: str | None = None
    file_path: str | None = None
    kind: str
    language: str | None = None
    name: str
    qualified_name: str | None = None
    start_line: int | None = None
    end_line: int | None = None

    text: str

    # mirrored provenance
    extractor: str
    extracted_at: str
    source_commit_hash: str | None = None
    confidence: float = 1.0

    metadata: dict[str, Any] = Field(default_factory=dict)


class IndexResult(BaseModel):
    workspace_id: str
    repository_id: str
    node_count: int
    edge_count: int
    chunk_count: int
