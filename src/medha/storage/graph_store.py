"""FalkorDB-backed graph store.

One graph per workspace (graph name = `workspace_id`). Repositories within a
workspace share the graph and are filtered by the `repository_id` property.
Re-indexing a single repository is drop-and-rebuild (v1 strategy).
"""
from __future__ import annotations

import json
import re
from typing import Any

from falkordb import FalkorDB

from medha.pipeline.models import Graph, GraphEdge, GraphNode

_SAFE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _label_for_kind(kind: str) -> str:
    """`function` -> `Function`, `repository` -> `Repository`."""
    pascal = "".join(part.capitalize() for part in kind.split("_"))
    if not _SAFE_NAME.match(pascal):
        raise ValueError(f"Unsafe node kind for Cypher label: {kind!r}")
    return pascal


def _rel_type_for_kind(kind: str) -> str:
    """`defines` -> `DEFINES`, `import_resolves_to` -> `IMPORT_RESOLVES_TO`."""
    upper = kind.upper().replace("-", "_")
    if not _SAFE_NAME.match(upper):
        raise ValueError(f"Unsafe edge kind for Cypher relationship type: {kind!r}")
    return upper


def _flatten_props(payload: dict[str, Any]) -> dict[str, Any]:
    """FalkorDB properties are scalar/array only. JSON-encode `metadata` and
    drop None values so absent properties stay absent rather than become null.
    """
    metadata = payload.pop("metadata", {}) or {}
    payload["metadata_json"] = json.dumps(metadata, sort_keys=True)
    return {k: v for k, v in payload.items() if v is not None}


def _node_props(node: GraphNode) -> dict[str, Any]:
    return _flatten_props(node.model_dump())


def _edge_props(edge: GraphEdge) -> dict[str, Any]:
    return _flatten_props(edge.model_dump())


class FalkorGraphStore:
    def __init__(self, url: str, workspace_id: str) -> None:
        self.client = FalkorDB.from_url(url)
        self.graph = self.client.select_graph(workspace_id)
        self._indexed_labels: set[str] = set()

    def drop_repository(self, repository_id: str) -> None:
        self.graph.query(
            "MATCH (n) WHERE n.repository_id = $rid DETACH DELETE n",
            {"rid": repository_id},
        )

    def replace_repository(self, graph: Graph) -> None:
        self.drop_repository(graph.repository_id)
        self._write_nodes(graph.nodes)
        self._write_edges(graph.edges)

    def _write_nodes(self, nodes: list[GraphNode]) -> None:
        by_label: dict[str, list[dict[str, Any]]] = {}
        for node in nodes:
            by_label.setdefault(_label_for_kind(node.kind), []).append(_node_props(node))
        for label, rows in by_label.items():
            self._ensure_id_index(label)
            self.graph.query(
                f"UNWIND $rows AS row CREATE (n:{label}) SET n = row",
                {"rows": rows},
            )

    def _write_edges(self, edges: list[GraphEdge]) -> None:
        by_type: dict[str, list[dict[str, Any]]] = {}
        for edge in edges:
            by_type.setdefault(_rel_type_for_kind(edge.kind), []).append({
                "source": edge.source,
                "target": edge.target,
                "props": _edge_props(edge),
            })
        for rel, rows in by_type.items():
            self.graph.query(
                f"UNWIND $rows AS row "
                f"MATCH (s {{id: row.source}}), (t {{id: row.target}}) "
                f"CREATE (s)-[r:{rel}]->(t) SET r = row.props",
                {"rows": rows},
            )

    def _ensure_id_index(self, label: str) -> None:
        if label in self._indexed_labels:
            return
        try:
            self.graph.query(f"CREATE INDEX FOR (n:{label}) ON (n.id)")
        except Exception:
            pass
        self._indexed_labels.add(label)
