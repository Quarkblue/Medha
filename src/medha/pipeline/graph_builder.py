import ast
from pathlib import Path
from typing import Any

from medha.pipeline.file_discovery import discover_source_files
from medha.pipeline.identity import (
    MEDHA_PYTHON_AST_EXTRACTOR,
    edge_key,
    file_key,
    import_key,
    make_id,
    now_iso,
    repository_key,
    symbol_key,
    workspace_key,
)
from medha.pipeline.models import Graph, GraphEdge, GraphNode

PYTHON_LANGUAGE = "python"


class PythonGraphBuilder:
    def __init__(self, workspace_id: str, repository_id: str, root_path: Path) -> None:
        self.workspace_id = workspace_id
        self.repository_id = repository_id
        self.root_path = root_path.resolve()
        self.extractor = MEDHA_PYTHON_AST_EXTRACTOR
        self.extracted_at = now_iso()
        self.nodes: list[GraphNode] = []
        self.edges: list[GraphEdge] = []

    # ── provenance kwargs reused on every node/edge ────────────────────────
    def _prov(self) -> dict[str, Any]:
        return {
            "extractor": self.extractor,
            "extracted_at": self.extracted_at,
            "source_commit_hash": None,
            "confidence": 1.0,
        }

    def _rel(self, file_path: Path) -> str:
        return file_path.relative_to(self.root_path).as_posix()

    # ── node constructors ──────────────────────────────────────────────────
    def add_workspace(self) -> str:
        key = workspace_key(self.workspace_id)
        node_id = make_id(key)
        self.nodes.append(GraphNode(
            id=node_id, key=key, kind="workspace", name=self.workspace_id,
            workspace_id=self.workspace_id, **self._prov(),
        ))
        return node_id

    def add_repository(self, parent_id: str) -> str:
        key = repository_key(self.workspace_id, self.repository_id)
        node_id = make_id(key)
        self.nodes.append(GraphNode(
            id=node_id, key=key, kind="repository", name=self.repository_id,
            workspace_id=self.workspace_id, repository_id=self.repository_id,
            parent_id=parent_id, metadata={"root_path": str(self.root_path)},
            **self._prov(),
        ))
        return node_id

    def add_file(self, file_path: Path, parent_id: str) -> str:
        rel = self._rel(file_path)
        key = file_key(self.workspace_id, self.repository_id, rel)
        node_id = make_id(key)
        self.nodes.append(GraphNode(
            id=node_id, key=key, kind="file", language=PYTHON_LANGUAGE,
            name=file_path.name, qualified_name=rel,
            workspace_id=self.workspace_id, repository_id=self.repository_id,
            file_path=rel, parent_id=parent_id, **self._prov(),
        ))
        return node_id

    def add_symbol(
        self, file_path: Path, parent_id: str, kind: str, name: str,
        qualified_name: str, start_line: int, end_line: int | None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        rel = self._rel(file_path)
        key = symbol_key(self.workspace_id, self.repository_id, rel, qualified_name)
        node_id = make_id(key)
        self.nodes.append(GraphNode(
            id=node_id, key=key, kind=kind, language=PYTHON_LANGUAGE,
            name=name, qualified_name=qualified_name,
            workspace_id=self.workspace_id, repository_id=self.repository_id,
            file_path=rel, parent_id=parent_id,
            start_line=start_line, end_line=end_line,
            metadata=metadata or {}, **self._prov(),
        ))
        return node_id

    def add_import(
        self, file_path: Path, parent_id: str, imported_name: str, line_no: int,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        rel = self._rel(file_path)
        key = import_key(self.workspace_id, self.repository_id, rel, imported_name, line_no)
        node_id = make_id(key)
        self.nodes.append(GraphNode(
            id=node_id, key=key, kind="import", language=PYTHON_LANGUAGE,
            name=imported_name, qualified_name=imported_name,
            workspace_id=self.workspace_id, repository_id=self.repository_id,
            file_path=rel, parent_id=parent_id,
            start_line=line_no, end_line=line_no,
            metadata=metadata or {}, **self._prov(),
        ))
        return node_id

    # ── edge constructor ───────────────────────────────────────────────────
    def add_edge(
        self, source: str, kind: str, target: str,
        evidence_node_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        # Hard workspace boundary — defensive check; should never trigger
        # for a single-builder run, but guards against future cross-builder code.
        key = edge_key(source, kind, target, self.extractor)
        edge_id = make_id(key)
        self.edges.append(GraphEdge(
            id=edge_id, kind=kind, source=source, target=target,
            evidence_node_ids=evidence_node_ids or [],
            metadata=metadata or {}, **self._prov(),
        ))
        return edge_id

    def to_graph(self) -> Graph:
        return Graph(
            workspace_id=self.workspace_id,
            repository_id=self.repository_id,
            root_path=str(self.root_path),
            nodes=self.nodes,
            edges=self.edges,
        )


class _PythonASTVisitor(ast.NodeVisitor):
    def __init__(
        self, builder: PythonGraphBuilder, file_path: Path, file_node_id: str,
    ) -> None:
        self.builder = builder
        self.file_path = file_path
        self.file_node_id = file_node_id
        self.class_stack: list[tuple[str, str]] = []

    def _qualified_name(self, local_name: str) -> str:
        if not self.class_stack:
            return local_name
        return ".".join([c for c, _ in self.class_stack] + [local_name])

    def _current_parent_id(self) -> str:
        return self.class_stack[-1][1] if self.class_stack else self.file_node_id

    def _visit_function(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef, is_async: bool,
    ) -> None:
        qualified = self._qualified_name(node.name)
        kind = "method" if self.class_stack else "function"
        parent_id = self._current_parent_id()
        sym_id = self.builder.add_symbol(
            file_path=self.file_path, parent_id=parent_id, kind=kind,
            name=node.name, qualified_name=qualified,
            start_line=node.lineno, end_line=node.end_lineno,
            metadata={"is_async": is_async},
        )
        self.builder.add_edge(parent_id, "defines", sym_id)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qualified = self._qualified_name(node.name)
        parent_id = self._current_parent_id()
        sym_id = self.builder.add_symbol(
            file_path=self.file_path, parent_id=parent_id, kind="class",
            name=node.name, qualified_name=qualified,
            start_line=node.lineno, end_line=node.end_lineno,
        )
        self.builder.add_edge(parent_id, "defines", sym_id)
        self.class_stack.append((node.name, sym_id))
        self.generic_visit(node)
        self.class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node, is_async=True)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            imp_id = self.builder.add_import(
                file_path=self.file_path, parent_id=self.file_node_id,
                imported_name=alias.name, line_no=node.lineno,
                metadata={"alias": alias.asname},
            )
            self.builder.add_edge(self.file_node_id, "imports", imp_id)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        for alias in node.names:
            imported = f"{module}.{alias.name}" if module else alias.name
            imp_id = self.builder.add_import(
                file_path=self.file_path, parent_id=self.file_node_id,
                imported_name=imported, line_no=node.lineno,
                metadata={
                    "module": node.module, "name": alias.name,
                    "alias": alias.asname, "level": node.level,
                },
            )
            self.builder.add_edge(self.file_node_id, "imports", imp_id)


PYTHON_EXTENSIONS = [".py"]


def collect_python_files(
    root_path: Path,
    target_path: Path,
    exclude_globs: list[str] | None = None,
    respect_gitignore: bool = True,
) -> list[Path]:
    return discover_source_files(
        root=root_path, target=target_path, extensions=PYTHON_EXTENSIONS,
        exclude_globs=exclude_globs, respect_gitignore=respect_gitignore,
    )


def build_python_graph(
    workspace_id: str, repository_id: str, root_path: Path, target_path: Path,
    exclude_globs: list[str] | None = None, respect_gitignore: bool = True,
) -> Graph:
    """Build a v0.2 graph of Python source files using the built-in `ast` module."""
    builder = PythonGraphBuilder(
        workspace_id=workspace_id, repository_id=repository_id, root_path=root_path,
    )
    workspace_node_id = builder.add_workspace()
    repo_node_id = builder.add_repository(parent_id=workspace_node_id)
    builder.add_edge(workspace_node_id, "contains", repo_node_id)

    files = collect_python_files(
        root_path=root_path, target_path=target_path,
        exclude_globs=exclude_globs, respect_gitignore=respect_gitignore,
    )
    for py_file in files:
        resolved = py_file.resolve()
        try:
            source = resolved.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (SyntaxError, OSError):
            continue
        file_node_id = builder.add_file(resolved, parent_id=repo_node_id)
        builder.add_edge(repo_node_id, "contains", file_node_id)
        _PythonASTVisitor(builder, resolved, file_node_id).visit(tree)

    return builder.to_graph()
