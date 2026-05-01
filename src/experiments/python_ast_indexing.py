import argparse
import ast
import json
from pathlib import Path
from typing import Any


def parse_python_file(file_path: Path) -> dict[str, Any]:
    source_code = file_path.read_text(encoding="utf-8")
    syntax_tree = ast.parse(source_code)
    
    discovered_symbols: list[dict[str, Any]] = []
    discovered_imports: list[dict[str, Any]] = []
    
    for syntax_node in ast.walk(syntax_tree):
        if isinstance(syntax_node, ast.ClassDef):
            discovered_symbols.append({
                "kind": "class",
                "name": syntax_node.name,
                "file": str(file_path),
                "start_line": syntax_node.lineno,
                "end_line": syntax_node.end_lineno,
            })
        
        elif isinstance(syntax_node, ast.FunctionDef | ast.AsyncFunctionDef):
            discovered_symbols.append({
                "kind": "function",
                "name": syntax_node.name,
                "file": str(file_path),
                "start_line": syntax_node.lineno,
                "end_line": syntax_node.end_lineno,
            })
        
        elif isinstance(syntax_node, ast.Import):
            for imported_module in syntax_node.names:
                discovered_imports.append({
                    "kind": "import",
                    "module": imported_module.name,
                    "alias": imported_module.asname,
                    "file": str(file_path),
                    "line": syntax_node.lineno,
                })
                
        elif isinstance(syntax_node, ast.ImportFrom):
            for imported_name in syntax_node.names:
                discovered_imports.append({
                    "kind": "import_from",
                    "module": syntax_node.module,
                    "name": imported_name.name,
                    "alias": imported_name.asname,
                    "level": syntax_node.level,
                    "file": str(file_path),
                    "line": syntax_node.lineno,
                })
                
    return {
        "file": str(file_path),
        "symbols": discovered_symbols,
        "imports": discovered_imports,
    }
    
def index_path(target_path: Path) -> list[dict[str, Any]]:
    if target_path.is_file():
        if target_path.suffix != ".py":
            return ValueError(f"Expected a Python file, got {target_path}")
    
        return [parse_python_file(target_path)]
    
    if target_path.is_dir():
        indexed_files = []
        
        for py_path in target_path.rglob("*.py"):
            if "__pycache__" in py_path.parts:
                continue
            
            indexed_files.append(parse_python_file(py_path))
            
        return indexed_files

    raise ValueError(f"Target path does not exist: {target_path}")
                
    
def main() -> None:
    parser = argparse.ArgumentParser(description="Extract: parse Python files with ast")
    parser.add_argument("target_path", help="Path to a Python file or folder to index")
    
    parsed_args = parser.parse_args()
    target_path = Path(parsed_args.target_path)
    
    indexed_files = index_path(target_path)
    
    print(json.dumps(indexed_files, indent=2))
    
if __name__ == "__main__":
    main()