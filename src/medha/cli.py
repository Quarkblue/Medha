import json
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from medha import workspace as ws_mod

app = typer.Typer(help="Medha — code intelligence for AI agents")
workspace_app = typer.Typer(help="Manage workspaces")
dev_app = typer.Typer(help="Dev/debug commands (search, inspect)")
app.add_typer(workspace_app, name="workspace")
app.add_typer(dev_app, name="dev")

console = Console()


def _resolve_or_exit(name: Optional[str]) -> dict[str, Any]:
    try:
        return ws_mod.resolve(name)
    except (RuntimeError, KeyError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)


# ── top-level commands ───────────────────────────────────────────────────────

@app.command()
def init() -> None:
    """Create a new Medha workspace."""
    name = typer.prompt("Workspace name")
    if name in ws_mod.load_registry():
        console.print(f"[red]Workspace '[bold]{name}[/bold]' already exists.[/red]")
        raise typer.Exit(1)

    default_store = str(Path.home() / ".medha-store" / name)
    store_path = typer.prompt("Knowledge base path", default=default_store)
    falkor_url = typer.prompt("FalkorDB URL", default=ws_mod.DEFAULT_FALKOR_URL)
    workspace = ws_mod.create_workspace(name, Path(store_path), falkor_url=falkor_url)
    ws_mod.set_active_name(name)

    console.print(Panel(
        f"[bold green]Workspace '{name}' created and set as active.[/bold green]\n\n"
        f"Knowledge base: [cyan]{workspace['store_path']}[/cyan]\n"
        f"FalkorDB:       [cyan]{workspace['falkor_url']}[/cyan]\n\n"
        "Next: [cyan]medha index <path> --repo-id <name>[/cyan]",
        border_style="green",
    ))


@app.command()
def index(
    target: str = typer.Argument(..., help="Path to a Python file or directory"),
    repo_id: str = typer.Option(..., "--repo-id", prompt="Repository ID", help="Identifier for this repository"),
    root_path: Optional[str] = typer.Option(None, "--root-path", help="Root path for relative IDs"),
    model: str = typer.Option("all-MiniLM-L6-v2", "--model", help="Embedding model"),
    workspace: Optional[str] = typer.Option(None, "--workspace", help="Workspace name (defaults to active)"),
    exclude: list[str] = typer.Option(
        [], "--exclude", "-x",
        help="Extra gitignore-style globs to skip. Repeatable.",
    ),
    no_gitignore: bool = typer.Option(
        False, "--no-gitignore",
        help="Ignore the repo's .gitignore (still applies the safety-net skip list).",
    ),
) -> None:
    """Index a repository into the active workspace."""
    from medha.pipeline.embedder import SentenceTransformerEmbedder
    from medha.pipeline.indexer import Indexer
    from medha.storage.graph_store import FalkorGraphStore
    from medha.storage.vector_store import LanceDBStore

    ws = _resolve_or_exit(workspace)
    target_path = Path(target).resolve()
    resolved_root = Path(root_path).resolve() if root_path else (
        target_path if target_path.is_dir() else target_path.parent
    )

    with console.status("[bold green]Loading embedder..."):
        embedder = SentenceTransformerEmbedder(model,   )
    vector_store = LanceDBStore(ws["store_path"])
    graph_store = FalkorGraphStore(
        url=ws.get("falkor_url") or ws_mod.DEFAULT_FALKOR_URL,
        workspace_id=ws["workspace_id"],
    )
    indexer = Indexer(embedder=embedder, vector_store=vector_store, graph_store=graph_store)

    with console.status("[bold green]Indexing..."):
        result = indexer.index_python_repository(
            workspace_id=ws["workspace_id"],
            repo_id=repo_id,
            root_path=resolved_root,
            target_path=target_path,
            graph_output_path=ws_mod.graph_path(ws, repo_id),
            exclude_globs=exclude,
            respect_gitignore=not no_gitignore,
        )

    ws_mod.record_repository(ws, repo_id, resolved_root)

    console.print(
        f"[green]Indexed[/green] '{repo_id}': "
        f"{result.node_count} nodes, {result.edge_count} edges, {result.chunk_count} chunks"
    )


@app.command()
def stats(
    workspace: Optional[str] = typer.Option(None, "--workspace"),
) -> None:
    """Show stats for a workspace."""
    ws = _resolve_or_exit(workspace)

    table = Table(title=f"Workspace: {ws['name']}", header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")

    table.add_row("Workspace ID", ws["workspace_id"])
    table.add_row("Store path", ws["store_path"])
    table.add_row("Repositories", str(len(ws["repositories"])))

    for repo in ws["repositories"]:
        gpath = ws_mod.graph_path(ws, repo["repo_id"])
        if gpath.exists():
            graph = json.loads(gpath.read_text(encoding="utf-8"))
            table.add_row(
                f"  {repo['repo_id']}",
                f"{len(graph['nodes'])} nodes, {len(graph['edges'])} edges",
            )

    console.print(table)


# ── workspace subcommands ────────────────────────────────────────────────────

@workspace_app.command("list")
def workspace_list() -> None:
    """List all workspaces."""
    registry = ws_mod.load_registry()
    if not registry:
        console.print("[yellow]No workspaces. Run `medha init` to create one.[/yellow]")
        return

    active = ws_mod.get_active_name()
    table = Table(header_style="bold cyan")
    table.add_column("", width=2)
    table.add_column("Name")
    table.add_column("Repositories", justify="right")
    table.add_column("Store path")

    for name, ws in registry.items():
        marker = "[green]●[/green]" if name == active else " "
        table.add_row(marker, name, str(len(ws["repositories"])), ws["store_path"])

    console.print(table)


@workspace_app.command("use")
def workspace_use(name: str = typer.Argument(...)) -> None:
    """Set the active workspace."""
    if name not in ws_mod.load_registry():
        console.print(f"[red]Workspace '[bold]{name}[/bold]' not found.[/red]")
        raise typer.Exit(1)
    ws_mod.set_active_name(name)
    console.print(f"[green]Active workspace:[/green] [bold]{name}[/bold]")


@workspace_app.command("info")
def workspace_info(name: Optional[str] = typer.Argument(None)) -> None:
    """Show details for a workspace."""
    ws = _resolve_or_exit(name)
    console.print(Panel(
        json.dumps(ws, indent=2),
        title=f"[bold]{ws['name']}[/bold]",
        border_style="cyan",
    ))


@workspace_app.command("delete")
def workspace_delete(
    name: str = typer.Argument(...),
    purge: bool = typer.Option(
        False, "--purge",
        help="Also delete the knowledge base directory and drop the FalkorDB graph",
    ),
) -> None:
    """Remove a workspace from the registry. With --purge, also wipes its data."""
    if name not in ws_mod.load_registry():
        console.print(f"[red]Workspace '[bold]{name}[/bold]' not found.[/red]")
        raise typer.Exit(1)

    ws = ws_mod.get_workspace(name)
    if not typer.confirm(f"Delete workspace '{name}'?", default=False):
        raise typer.Exit()

    if purge:
        store = Path(ws["store_path"])
        if store.exists() and typer.confirm(f"Also delete {store}?", default=False):
            import shutil
            shutil.rmtree(store)
            console.print(f"[yellow]Deleted {store}[/yellow]")

        falkor_url = ws.get("falkor_url") or ws_mod.DEFAULT_FALKOR_URL
        graph_name = ws["workspace_id"]
        if typer.confirm(
            f"Also drop FalkorDB graph '{graph_name}' at {falkor_url}?", default=False
        ):
            from medha.storage.graph_store import FalkorGraphStore
            try:
                gs = FalkorGraphStore(url=falkor_url, workspace_id=graph_name)
                gs.graph.delete()
                console.print(f"[yellow]Dropped FalkorDB graph {graph_name}[/yellow]")
            except Exception as e:
                console.print(f"[red]FalkorDB drop skipped: {e}[/red]")

    ws_mod.delete_workspace(name)
    console.print(f"[green]Workspace '{name}' removed.[/green]")


# ── dev subcommands (testing/debugging only — not the real product surface) ──

@dev_app.command("search")
def dev_search(
    query: str = typer.Argument(...),
    repo_id: Optional[str] = typer.Option(None, "--repo-id"),
    model: str = typer.Option("all-MiniLM-L6-v2", "--model"),
    top_k: int = typer.Option(5, "--top-k", "-k"),
    workspace: Optional[str] = typer.Option(None, "--workspace"),
) -> None:
    """Sanity-check semantic search (real search will live in the MCP server)."""
    from medha.pipeline.embedder import SentenceTransformerEmbedder
    from medha.storage.vector_store import LanceDBStore

    ws = _resolve_or_exit(workspace)
    if not ws["repositories"]:
        console.print("[red]No repositories indexed.[/red]")
        raise typer.Exit(1)

    repos = [repo_id] if repo_id else [r["repo_id"] for r in ws["repositories"]]
    store = LanceDBStore(ws["store_path"])

    with console.status("[bold green]Searching..."):
        embedder = SentenceTransformerEmbedder(model)
        vector = embedder.embed([query])[0]
        results: list[dict[str, Any]] = []
        for rid in repos:
            results.extend(store.search(rid, vector, top_k))
        results.sort(key=lambda r: r.get("_distance", 1.0))

    table = Table(show_header=True, header_style="bold cyan", expand=True)
    table.add_column("Dist", width=6)
    table.add_column("Repo", width=10)
    table.add_column("Kind", width=8)
    table.add_column("Name")
    table.add_column("Path")
    table.add_column("Lines", width=10)

    for row in results[:top_k]:
        start = row.get("start_line") or "—"
        end = row.get("end_line") or "—"
        table.add_row(
            f"{row.get('_distance', 0):.3f}",
            row.get("repository_id") or "—",
            row["kind"],
            row.get("qualified_name") or row.get("name") or "—",
            row.get("file_path") or "—",
            f"{start}-{end}",
        )

    console.print(table)


@dev_app.command("cypher")
def dev_cypher(
    query: str = typer.Argument(..., help="Cypher query to run against the workspace graph"),
    workspace: Optional[str] = typer.Option(None, "--workspace"),
) -> None:
    """Run an ad-hoc Cypher query against the active workspace's FalkorDB graph."""
    from medha.storage.graph_store import FalkorGraphStore

    ws = _resolve_or_exit(workspace)
    store = FalkorGraphStore(
        url=ws.get("falkor_url") or ws_mod.DEFAULT_FALKOR_URL,
        workspace_id=ws["workspace_id"],
    )
    result = store.graph.query(query)
    rows = result.result_set or []
    headers = list(result.header) if getattr(result, "header", None) else [
        f"col{i}" for i in range(len(rows[0]) if rows else 0)
    ]

    table = Table(show_header=True, header_style="bold cyan", expand=True)
    for h in headers:
        table.add_column(str(h[1]) if isinstance(h, (list, tuple)) and len(h) > 1 else str(h))
    for row in rows:
        table.add_row(*[str(cell) for cell in row])
    console.print(table)
    console.print(f"[dim]{len(rows)} row(s)[/dim]")


if __name__ == "__main__":
    app()
