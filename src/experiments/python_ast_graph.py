import argparse
import ast
import json
from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field


class GraphNode(BaseModel):
    id: str
    kind: str
    name: str
    path: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    id: str
    kind: str
    source: str
    target: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphBuilder:
    def __init__(self, repo_id: str, root_path: Path) -> None:
        self.repo_id = repo_id
        self.root_path = root_path.resolve()
        self.nodes: list[GraphNode] = []
        self.edges: list[GraphEdge] = []

    def _make_repo_node_id(self) -> str:
        return f"repo:{self.repo_id}"

    def _make_file_node_id(self, file_path: Path) -> str:
        rel_file_path = file_path.relative_to(self.root_path)
        return f"file:{self.repo_id}:{rel_file_path.as_posix()}"

    def _make_symbol_node_id(self, file_path: Path, qualified_name: str) -> str:
        rel_file_path = file_path.relative_to(self.root_path)
        return f"symbol:{self.repo_id}:{rel_file_path.as_posix()}::{qualified_name}"

    def _make_import_node_id(self, file_path: Path, imported_name: str, line_no: int) -> str:
        rel_file_path = file_path.relative_to(self.root_path)
        return f"import:{self.repo_id}:{rel_file_path.as_posix()}:{imported_name}:{line_no}"

    def _make_edge_id(self, source: str, edge_kind: str, target: str) -> str:
        return f"edge:{source}->{edge_kind}->{target}"

    def add_repo(self) -> str:
        repo_node_id = self._make_repo_node_id()
        self.nodes.append(GraphNode(
            id=repo_node_id,
            kind="repository",
            name=self.repo_id,
            path=str(self.root_path),
        ))
        return repo_node_id

    def add_file(self, file_path: Path) -> str:
        resolved_file_path = file_path.resolve()
        file_node_id = self._make_file_node_id(resolved_file_path)
        rel_file_path = resolved_file_path.relative_to(self.root_path)
        self.nodes.append(GraphNode(
            id=file_node_id,
            kind="file",
            name=resolved_file_path.name,
            path=str(rel_file_path),
            metadata={"relative_path": rel_file_path.as_posix()}
        ))
        return file_node_id

    def add_symbol(self, file_path: Path, kind: str, name: str, qualified_name: str, start_line: int, end_line: int | None, metadata: dict[str, Any] | None = None) -> str:
        res_file_path = file_path.resolve()
        symbol_node_id = self._make_symbol_node_id(res_file_path, qualified_name)
        self.nodes.append(GraphNode(
            id=symbol_node_id,
            kind=kind,
            name=name,
            path=str(res_file_path),
            start_line=start_line,
            end_line=end_line,
            metadata={
                "qualified_name": qualified_name,
                **(metadata or {})
            }
        ))
        return symbol_node_id

    def add_import(self, file_path: Path, imported_name: str, line_no: int, metadata: dict[str, Any] | None = None) -> str:
        resolved_file_path = file_path.resolve()
        import_node_id = self._make_import_node_id(resolved_file_path, imported_name, line_no)
        self.nodes.append(GraphNode(
            id=import_node_id,
            kind="import",
            name=imported_name,
            path=str(resolved_file_path),
            start_line=line_no,
            end_line=line_no,
            metadata=metadata or {},
        ))
        return import_node_id

    def add_edge(self, source: str, edge_kind: str, target: str, metadata: dict[str, Any] | None = None) -> str:
        edge_id = self._make_edge_id(source, edge_kind, target)
        self.edges.append(GraphEdge(
            id=edge_id,
            kind=edge_kind,
            source=source,
            target=target,
            metadata=metadata or {},
        ))
        return edge_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "0.1",
            "repository_id": self.repo_id,
            "root_path": str(self.root_path),
            "nodes": [node.model_dump() for node in self.nodes],
            "edges": [edge.model_dump() for edge in self.edges],
        }


class PythonASTGraphVisitor(ast.NodeVisitor):
    def __init__(self, builder: GraphBuilder, file_path: Path, file_node_id: str) -> None:
        self.graph_builder = builder
        self.file_path = file_path
        self.file_node_id = file_node_id
        self.class_stack: list[tuple[str, str]] = []

    def _make_qualified_name(self, local_name: str) -> str:
        if not self.class_stack:
            return local_name
        parent_class_names = [class_name for class_name, _class_node_id in self.class_stack]
        return ".".join([*parent_class_names, local_name])

    def _visit_function(self, syntax_node: ast.FunctionDef | ast.AsyncFunctionDef, is_async: bool) -> None:
        qualified_name = self._make_qualified_name(syntax_node.name)
        node_kind = "method" if self.class_stack else "function"
        function_node_id = self.graph_builder.add_symbol(
            file_path=self.file_path,
            kind=node_kind,
            name=syntax_node.name,
            qualified_name=qualified_name,
            start_line=syntax_node.lineno,
            end_line=syntax_node.end_lineno,
            metadata={"is_async": is_async},
        )
        parent_node_id = self.class_stack[-1][1] if self.class_stack else self.file_node_id
        self.graph_builder.add_edge(parent_node_id, "defines", function_node_id)
        self.generic_visit(syntax_node)

    def visit_ClassDef(self, syntax_node: ast.ClassDef) -> None:
        qualified_name = self._make_qualified_name(syntax_node.name)
        class_node_id = self.graph_builder.add_symbol(
            file_path=self.file_path,
            kind="class",
            name=syntax_node.name,
            qualified_name=qualified_name,
            start_line=syntax_node.lineno,
            end_line=syntax_node.end_lineno,
        )
        parent_node_id = self.class_stack[-1][1] if self.class_stack else self.file_node_id
        self.graph_builder.add_edge(parent_node_id, "defines", class_node_id)
        self.class_stack.append((syntax_node.name, class_node_id))
        self.generic_visit(syntax_node)
        self.class_stack.pop()

    def visit_FunctionDef(self, syntax_node: ast.FunctionDef) -> None:
        self._visit_function(syntax_node, is_async=False)

    def visit_AsyncFunctionDef(self, syntax_node: ast.AsyncFunctionDef) -> None:
        self._visit_function(syntax_node, is_async=True)

    def visit_Import(self, syntax_node: ast.Import) -> None:
        for imported_module in syntax_node.names:
            import_node_id = self.graph_builder.add_import(
                file_path=self.file_path,
                imported_name=imported_module.name,
                line_no=syntax_node.lineno,
                metadata={"alias": imported_module.asname},
            )
            self.graph_builder.add_edge(self.file_node_id, "imports", import_node_id)

    def visit_ImportFrom(self, syntax_node: ast.ImportFrom) -> None:
        module_name = syntax_node.module or ""
        for imported_symbol in syntax_node.names:
            imported_name = (
                f"{module_name}.{imported_symbol.name}" if module_name else imported_symbol.name
            )
            import_node_id = self.graph_builder.add_import(
                file_path=self.file_path,
                imported_name=imported_name,
                line_no=syntax_node.lineno,
                metadata={
                    "module": syntax_node.module,
                    "name": imported_symbol.name,
                    "alias": imported_symbol.asname,
                    "level": syntax_node.level,
                },
            )
            self.graph_builder.add_edge(self.file_node_id, "imports", import_node_id)


def add_python_file_to_graph(graph_builder: GraphBuilder, file_path: Path) -> None:
    resolved_file_path = file_path.resolve()
    source_code = resolved_file_path.read_text(encoding="utf-8")
    syntax_tree = ast.parse(source_code)
    file_node_id = graph_builder.add_file(resolved_file_path)
    visitor = PythonASTGraphVisitor(graph_builder, resolved_file_path, file_node_id)
    visitor.visit(syntax_tree)


def collect_python_files(target_path: Path) -> list[Path]:
    if target_path.is_file():
        return [target_path]
    return [
        p for p in target_path.rglob("*.py")
        if "__pycache__" not in p.parts
    ]


def build_python_ast_graph(repo_id: str, root_path: Path, target_path: Path) -> GraphBuilder:
    graph_builder = GraphBuilder(repo_id=repo_id, root_path=root_path)
    repo_node_id = graph_builder.add_repo()

    for py_file in collect_python_files(target_path):
        try:
            add_python_file_to_graph(graph_builder, py_file)
            file_node_id = graph_builder._make_file_node_id(py_file.resolve())
            graph_builder.add_edge(repo_node_id, "contains", file_node_id)
        except SyntaxError as e:
            import sys
            print(f"[warn] skipping {py_file}: {e}", file=sys.stderr)

    return graph_builder


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a graph from Python source files")
    parser.add_argument("target_path", help="Path to a Python file or directory to index")
    parser.add_argument("--repo-id", default="local", help="Repository identifier (default: local)")
    parser.add_argument("--root-path", help="Root path for relative IDs (default: target_path or its parent)")

    args = parser.parse_args()
    target_path = Path(args.target_path).resolve()

    if args.root_path:
        root_path = Path(args.root_path).resolve()
    else:
        root_path = target_path if target_path.is_dir() else target_path.parent

    graph_builder = build_python_ast_graph(
        repo_id=args.repo_id,
        root_path=root_path,
        target_path=target_path,
    )

    print(json.dumps(graph_builder.to_dict(), indent=2))


if __name__ == "__main__":
    main()

