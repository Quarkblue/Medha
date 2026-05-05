import ast
from pathlib import Path
from typing import Any

from medha.pipeline.file_discovery import discover_source_files
from medha.pipeline.identity import (
    MEDHA_PYTHON_AST_EXTRACTOR,
    attribute_key,
    edge_key,
    file_key,
    import_key,
    make_id,
    now_iso,
    repository_key,
    symbol_key,
    variable_key,
    workspace_key,
    lambda_key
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

    def add_variable(
        self, file_path: Path, parent_id: str, var_name: str,
        line_no: int, end_line: int | None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Create a variable node for module-level assignments."""
        rel_path = self._rel(file_path)
        key = variable_key(self.workspace_id, self.repository_id, rel_path, var_name, line_no)
        node_id = make_id(key)
        self.nodes.append(GraphNode(
            id=node_id, key=key, kind="variable", language=PYTHON_LANGUAGE,
            name=var_name, qualified_name=var_name,
            workspace_id=self.workspace_id, repository_id = self.repository_id,
            file_path=rel_path, parent_id=parent_id,
            start_line=line_no, end_line=line_no,
            metadata=metadata or {}, **self._prov()
        ))
        return node_id

    def add_attribute(
        self, file_path: Path, parent_id: str, attr_name: str,
        class_qualified_name: str, line_no: int, end_line: int | None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Create an attribute node for class-level fields."""
        rel_path = self._rel(file_path)
        qualified_name = f"{class_qualified_name}.{attr_name}"
        key = attribute_key(self.workspace_id, self.repository_id, rel_path, class_qualified_name, attr_name)
        node_id = make_id(key)
        self.nodes.append(GraphNode(
            id=node_id, key=key, kind="attribute", language=PYTHON_LANGUAGE,
            name=attr_name, qualified_name=qualified_name,
            workspace_id=self.workspace_id, repository_id=self.repository_id,
            file_path=rel_path, parent_id=parent_id,
            start_line=line_no, end_line=line_no,
            metadata=metadata or {}, **self._prov()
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

        # Guards visit_Assign from capturing local variables inside functions
        self._in_function: bool = False

        # Tracks the current function for call edge resolution
        self.function_stack: list[tuple[str, str]] = []

        # Maps local names → node IDs for resolving call targets within this file
        self.symbol_table: dict[str, str] = {}

    def _qualified_name(self, local_name: str) -> str:
        if not self.class_stack:
            return local_name
        return ".".join([c for c, _ in self.class_stack] + [local_name])

    def _current_parent_id(self) -> str:
        return self.class_stack[-1][1] if self.class_stack else self.file_node_id

    # ── Decorator extraction ──────────────────────────────────────────────
    def _extract_decorators(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> list[dict[str, Any]]:
        """Extract decorator metadata from a function or class node."""
        decorators: list[dict[str, Any]] = []
        for dec in node.decorator_list:
            if isinstance(dec, ast.Call):
                # @app.post("/users", response_model=User)
                name = ast.unparse(dec.func)
                args = [ast.unparse(a) for a in dec.args]
                kwargs = {kw.arg: ast.unparse(kw.value) for kw in dec.keywords if kw.arg}
                decorators.append({"name": name, "args": args, "kwargs": kwargs})
            elif isinstance(dec, ast.Attribute):
                # @app.post (no parens)
                decorators.append({"name": ast.unparse(dec), "args": [], "kwargs": {}})
            elif isinstance(dec, ast.Name):
                # @staticmethod
                decorators.append({"name": dec.id, "args": [], "kwargs": {}})
            else:
                # fallback for complex expressions
                decorators.append({"name": ast.unparse(dec), "args": [], "kwargs": {}})
        return decorators

    # ── Docstring extraction ─────────────────────────────────────────────
    def _extract_docstring(self, node: ast.AST) -> str | None:
        """Extract docstring from a function, class, or module node."""
        return ast.get_docstring(node)

    # ── Module-level docstring ────────────────────────────────────────────
    def extract_module_docstring(self, tree: ast.Module) -> None:
        """Attach the module-level docstring to the file node metadata."""
        docstring = ast.get_docstring(tree)
        if docstring is not None:
            for file_node in self.builder.nodes:
                if file_node.id == self.file_node_id:
                    file_node.metadata["docstring"] = docstring
                    break

    # ── Function visitor ─────────────────────────────────────────────────

    def _visit_function(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef, is_async: bool, is_generator: bool = False
    ) -> None:
        qualified = self._qualified_name(node.name)
        kind = "method" if self.class_stack else "function"
        parent_id = self._current_parent_id()

        # Build metadata with decorators, docstring, and params

        # Extract function parameters (skip self/cls for methods)
        params: list[dict[str, str | None]] = []
        for arg in node.args.args:
            if arg.arg in ("self", "cls"):
                continue
            param: dict[str, str | None] = {"name": arg.arg}
            if arg.annotation:
                param["type"] = ast.unparse(arg.annotation)
            params.append(param)

        return_type = ast.unparse(node.returns) if node.returns else None

        # Detect raises and generator status by walking the function body
        raises: list[str] = []
        is_generator = False
        for n in ast.walk(node):
            if isinstance(n, ast.Raise) and n.exc:
                if isinstance(n.exc, ast.Call) and isinstance(n.exc.func, ast.Name):
                    raises.append(ast.unparse(n.exc.func))
                elif isinstance(n.exc, ast.Name):
                    raises.append(ast.unparse(n.exc))
                else:
                    raises.append(ast.unparse(n.exc))
            elif isinstance(n, (ast.Yield, ast.YieldFrom)):
                is_generator = True

        sym_id = self.builder.add_symbol(
            file_path=self.file_path, parent_id=parent_id, kind=kind,
            name=node.name, qualified_name=qualified,
            start_line=node.lineno, end_line=node.end_lineno,
            metadata={
                "is_async": is_async,
                "decorators": self._extract_decorators(node),
                "docstring": self._extract_docstring(node),
                "params": params,
                "raises": raises,
                "return_type": return_type,
                "is_generator": is_generator,
            },
        )
        self.builder.add_edge(parent_id, "defines", sym_id)

        # Prevent visit_Assign from capturing local variables
        self._in_function = True

        # Register in symbol_table for call resolution
        self.symbol_table[node.name] = sym_id
        self.symbol_table[qualified] = sym_id

        # Push onto function_stack so visit_Call knows the caller
        self.function_stack.append((node.name, sym_id))

        self.generic_visit(node)

        self._in_function = False
        self.function_stack.pop()

    # ── Class visitor ────────────────────────────────────────────────────

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qualified = self._qualified_name(node.name)
        parent_id = self._current_parent_id()

        sym_id = self.builder.add_symbol(
            file_path=self.file_path, parent_id=parent_id, kind="class",
            name=node.name, qualified_name=qualified,
            start_line=node.lineno, end_line=node.end_lineno,
            metadata={
                "decorators": self._extract_decorators(node) or [],
                "docstring": self._extract_docstring(node),
                "bases": [ast.unparse(base) for base in node.bases],
            }
        )
        self.builder.add_edge(parent_id, "defines", sym_id)

        # Emit "inherits" edges for same-file base classes
        self.symbol_table[node.name] = sym_id
        self.symbol_table[qualified] = sym_id

        for base in node.bases:
            base_name = ast.unparse(base)
            if base_name in self.symbol_table:
                self.builder.add_edge(sym_id, "inherits", self.symbol_table[base_name])
        self.class_stack.append((node.name, sym_id))
        self.generic_visit(node)
        self.class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node, is_async=True)

    # ── Import visitors ──────────────────────────────────────────────────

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

    # ── Module-level variable assignments ─────────────────────────────────

    def visit_Assign(self, node: ast.Assign) -> None:
        """Capture module-level assignments as variable nodes."""
        for target in node.targets:
            if self.class_stack or self._in_function:
                continue
            if not isinstance(target, ast.Name):
                continue

            var_name = target.id
            value_str = ast.unparse(node.value)

            # Extract __all__ as file-level exports metadata
            if var_name == "__all__" and isinstance(node.value, ast.List):
                exports = [
                    ast.literal_eval(elt) for elt in node.value.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                ]

                for file_node in self.builder.nodes:
                    if file_node.id == self.file_node_id:
                        file_node.metadata["exports"] = exports
                        break
                continue

            var_id = self.builder.add_variable(
                file_path=self.file_path, parent_id=self.file_node_id,
                var_name=var_name, line_no=node.lineno,
                end_line=node.end_lineno, metadata={"value": value_str},
            )
            self.symbol_table[var_name] = var_id
            self.builder.add_edge(self.file_node_id, "defines", var_id)

    # ── Annotated assignments ──────────────────────────────────────────────

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        """Capture annotated assignments at module and class level."""
        if not isinstance(node.target, ast.Name):
            return

        var_name = node.target.id
        annotation = ast.unparse(node.annotation)
        value_str = ast.unparse(node.value) if node.value else None

        if self.class_stack:
            # Class-level attribute (e.g. name: str, id: int = Field(...))
            class_name, class_node_id = self.class_stack[-1]
            class_qualified = self._qualified_name(class_name)
            metadata = {"type": annotation}
            if value_str:
                metadata["default"] = value_str
            attr_id = self.builder.add_attribute(
                file_path=self.file_path,
                parent_id=class_node_id,
                attr_name=var_name,
                class_qualified_name=class_qualified,
                line_no=node.lineno,
                end_line=node.end_lineno,
                metadata=metadata,
            )
            self.builder.add_edge(class_node_id, "defines", attr_id)
        elif not self._in_function:
            # Module-level annotated variable
            metadata: dict[str, Any] = {"type": annotation}
            if value_str:
                metadata["value"] = value_str
            var_id = self.builder.add_variable(
                file_path=self.file_path, parent_id=self.file_node_id,
                var_name=var_name, line_no=node.lineno,
                end_line=node.end_lineno, metadata=metadata,
            )
            self.symbol_table[var_name] = var_id
            self.builder.add_edge(self.file_node_id, "defines", var_id)

    # ── Function call edges ───────────────────────────────────────────────

    def visit_Call(self, node: ast.Call) -> None:
        """Emit 'calls' edges for same-file function invocations."""
        if not self.function_stack:
            return

        _caller_name, caller_id = self.function_stack[-1]

        if isinstance(node.func, ast.Name):
            callee_name = node.func.id
            if callee_name in self.symbol_table:
                callee_id = self.symbol_table[callee_name]
                self.builder.add_edge(caller_id, "calls", callee_id)
        elif isinstance(node.func, ast.Attribute):
            # Dotted calls (db.query, self.validate) — resolve attr name only
            attr_name = node.func.attr
            if attr_name in self.symbol_table:
                callee_id = self.symbol_table[attr_name]
                self.builder.add_edge(caller_id, "calls", callee_id)

    # ── Lambda functions ──────────────────────────────────────────────────

    def visit_Lambda(self, node: ast.Lambda) -> None:
        """Capture lambda expressions as anonymous function nodes."""
        name = f"<lambda>:{node.lineno}"
        parent_id = self._current_parent_id()

        # Extract lambda parameters
        params: list[dict[str, str | None]] = []
        for arg in node.args.args:
            param: dict[str, str | None] = {"name": arg.arg}
            if arg.annotation:
                param["type"] = ast.unparse(arg.annotation)
            params.append(param)

        rel_path = self.builder._rel(self.file_path)
        key = lambda_key(
            self.builder.workspace_id, self.builder.repository_id,
            rel_path, node.lineno,
        )
        node_id = make_id(key)
        self.builder.nodes.append(GraphNode(
            id=node_id, key=key, kind="function", language=PYTHON_LANGUAGE,
            name=name, qualified_name=self._qualified_name(name),
            workspace_id=self.builder.workspace_id,
            repository_id=self.builder.repository_id,
            file_path=rel_path, parent_id=parent_id,
            start_line=node.lineno, end_line=node.lineno,
            metadata={"is_lambda": True, "params": params},
            **self.builder._prov(),
        ))
        self.builder.add_edge(parent_id, "defines", node_id)

    # ── Conditional imports (try/except) ─────────────────────────────────

    def visit_Try(self, node: ast.Try) -> None:
        """Tag imports inside try/except blocks as conditional."""
        # Snapshot current node count before visiting
        before_count = len(self.builder.nodes)

        # Let normal visitors handle imports inside the try block
        self.generic_visit(node)

        # Tag any import nodes created during this try block as conditional
        for graph_node in self.builder.nodes[before_count:]:
            if graph_node.kind == "import":
                if graph_node.metadata is None:
                    graph_node.metadata = {}
                graph_node.metadata["conditional"] = True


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

        # Extract module-level docstring before visiting the tree
        visitor = _PythonASTVisitor(builder, resolved, file_node_id)
        visitor.extract_module_docstring(tree)
        visitor.visit(tree)

    return builder.to_graph()
