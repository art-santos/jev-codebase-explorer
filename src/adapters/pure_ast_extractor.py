# src/adapters/pure_ast_extractor.py
import ast
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

def python_node_to_dict(node: Any) -> Any:
    """Recursively converts a Python AST node object into a pure, complete JSON-serializable dictionary."""
    if isinstance(node, ast.AST):
        result: dict[str, Any] = {"_type": node.__class__.__name__}

        if hasattr(node, "lineno"):
            result["_lineno"] = node.lineno
        if hasattr(node, "col_offset"):
            result["_col_offset"] = node.col_offset
        if hasattr(node, "end_lineno"):
            result["_end_lineno"] = node.end_lineno
        if hasattr(node, "end_col_offset"):
            result["_end_col_offset"] = node.end_col_offset

        for field, value in ast.iter_fields(node):
            result[field] = python_node_to_dict(value)
        return result

    elif isinstance(node, list):
        return [python_node_to_dict(item) for item in node]

    return node


class PureAstExtractor:
    """Pure, un-opinionated AST extractor for multiple languages.

    Extracts the complete, raw structural AST. Filtering and zoom-out
    are applied in downstream stages.
    """

    def __init__(self, ast_grep_bin: str | None = None):
        self.ast_grep_bin = self._resolve_ast_grep(ast_grep_bin)

    def _resolve_ast_grep(self, explicit: str | None = None) -> str:
        candidates = [
            explicit,
            os.environ.get("AST_GREP_BIN"),
            "/home/dev-env/.local/bin/ast-grep",
            shutil.which("ast-grep"),
            shutil.which("sg"),
        ]
        for c in candidates:
            if c and os.path.exists(c) and os.access(c, os.X_OK):
                return c
        return "ast-grep"

    def extract_python(self, content: str, file_path: str = "") -> dict[str, Any]:
        """Parses Python source code into a pure, full AST dictionary."""
        try:
            tree = ast.parse(content, filename=file_path or "<stdin>")
            return {
                "language": "python",
                "file_path": file_path,
                "ast": python_node_to_dict(tree),
            }
        except Exception as e:
            return {
                "language": "python",
                "file_path": file_path,
                "error": str(e),
                "ast": None,
            }

    def extract_polyglot(self, file_path: str) -> dict[str, Any]:
        """Extracts complete AST structure using ast-grep (Tree-sitter) for TypeScript, JS, Rust, Go, etc."""
        abs_path = Path(file_path).resolve()
        if not abs_path.exists():
            return {
                "language": "unknown",
                "file_path": str(file_path),
                "error": f"File not found: {file_path}",
                "items": [],
            }

        cmd = [self.ast_grep_bin, "outline", "--items", "all", "--json=compact", str(abs_path)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                if data:
                    entry = data[0]
                    return {
                        "language": entry.get("language", "unknown"),
                        "file_path": entry.get("path", str(file_path)),
                        "items": entry.get("items", []),
                    }
        except Exception as e:
            return {
                "language": "unknown",
                "file_path": str(file_path),
                "error": str(e),
                "items": [],
            }

        return {
            "language": "unknown",
            "file_path": str(file_path),
            "items": [],
        }

    def extract_file(self, file_path: str) -> dict[str, Any]:
        """Dispatcher that selects the appropriate pure AST extractor based on file extension."""
        p = Path(file_path).resolve()
        if not p.exists():
            return {"file_path": file_path, "error": "File not found"}

        if p.suffix == ".py":
            content = p.read_text(encoding="utf-8", errors="replace")
            return self.extract_python(content, str(p))
        else:
            return self.extract_polyglot(str(p))

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python3 -m src.adapters.pure_ast_extractor <path_to_file> [--output <out.json>]")
        sys.exit(1)

    target = sys.argv[1]
    extractor = PureAstExtractor()
    result = extractor.extract_file(target)

    if "--output" in sys.argv or "-o" in sys.argv:
        out_idx = sys.argv.index("--output") if "--output" in sys.argv else sys.argv.index("-o")
        out_file = sys.argv[out_idx + 1]
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"Pure AST successfully written to {out_file}")
    else:
        try:
            print(json.dumps(result, indent=2))
        except BrokenPipeError:
            pass
