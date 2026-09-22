# src/adapters/ast_grep_navigator.py
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any
from src.domain.entities import (
    FileAstOutline,
    SchemaItem,
    DependencyItem,
)
from src.domain.ports import IAstNavigator
from src.adapters.pure_ast_extractor import PureAstExtractor
from src.adapters.ast_filters import (
    filter_python_ast,
    filter_polyglot_ast,
    AstViewFilter,
)

TSP_IMPORT_REGEX = re.compile(r"""import\s+["']([^"']+)["'];?""", re.MULTILINE)
TSP_MODEL_REGEX = re.compile(
    r"""(?:@doc\([^\)]*\)\s*)*(?:model|interface)\s+([A-Za-z0-9_]+)(?:\s+extends\s+[A-Za-z0-9_]+)?\s*\{([^}]*)\}""",
    re.DOTALL,
)

IGNORED_TREE_NAMES = {
    "node_modules",
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "dist",
    "build",
    ".next",
    ".cache",
}

class AstGrepNavigator(IAstNavigator):
    """AST navigation adapter featuring Pure AST Extraction + Progressive Disclosure Filtering."""

    def __init__(self, ast_grep_bin: str | None = None):
        self.extractor = PureAstExtractor(ast_grep_bin)
        self.bin_path = self.extractor.ast_grep_bin

    def _scan_live_tree(self, root: Path, depth: int) -> dict[str, Any]:
        """Scans the live filesystem respecting symlinks, documentation, and configuration files."""
        def _scan(path: Path, cur_depth: int, logical_path: str = "/") -> dict[str, Any] | None:
            resolved = path.resolve() if path.is_symlink() else path
            if not resolved.exists():
                return None

            is_dir = resolved.is_dir()
            name = path.name or root.name

            node: dict[str, Any] = {
                "name": name,
                "path": logical_path,
                "type": "directory" if is_dir else "file",
            }
            if path.is_symlink():
                node["is_symlink"] = True

            if is_dir:
                try:
                    entries = sorted(
                        [x for x in resolved.iterdir() if x.name not in IGNORED_TREE_NAMES],
                        key=lambda x: (
                            0 if (x.resolve().is_dir() if (x.is_symlink() and x.resolve().exists()) else x.is_dir()) else 1,
                            x.name.lower(),
                        ),
                    )
                except Exception:
                    entries = []

                node["item_count"] = len(entries)

                if cur_depth < depth:
                    sub_nodes = []
                    for child in entries:
                        child_logical = f"{logical_path.rstrip('/')}/{child.name}"
                        sub_node = _scan(child, cur_depth + 1, child_logical)
                        if sub_node:
                            sub_nodes.append(sub_node)
                    node["children"] = sub_nodes
                else:
                    dirs = [
                        e.name for e in entries
                        if (e.resolve().is_dir() if (e.is_symlink() and e.resolve().exists()) else e.is_dir())
                    ]
                    files = [
                        e.name for e in entries
                        if not (e.resolve().is_dir() if (e.is_symlink() and e.resolve().exists()) else e.is_dir())
                    ]
                    node["sub_directories"] = dirs
                    node["files_count"] = len(files)
            else:
                node["ext"] = path.suffix

            return node

        raw_tree = _scan(root, 0, "/") or {"name": root.name, "path": "/", "type": "directory", "children": []}
        return AstViewFilter.zoom_level_1_topology(raw_tree)

    def get_tree_overview(self, root_path: str, depth: int = 1) -> dict:
        """Returns depth-limited directory and file hierarchy overview with category grouping."""
        abs_root = Path(root_path).resolve()
        if not abs_root.exists():
            return {
                "error": f"Root path does not exist: {root_path}",
                "depth": depth,
                "children": [],
            }

        return self._scan_live_tree(abs_root, depth)

    def _parse_typespec_outline(self, file_path: str) -> FileAstOutline:
        abs_p = Path(file_path).resolve()
        if not abs_p.exists():
            return FileAstOutline(path=str(file_path))

        content = abs_p.read_text(encoding="utf-8", errors="replace")
        deps: list[DependencyItem] = []
        for imp in TSP_IMPORT_REGEX.findall(content):
            clean_imp = imp.strip("\"'")
            deps.append(DependencyItem(source=clean_imp, is_relative=clean_imp.startswith(".")))

        schemas: list[SchemaItem] = []
        for match in TSP_MODEL_REGEX.finditer(content):
            name = match.group(1)
            body = match.group(2)
            fields = []
            for line in body.splitlines():
                line = line.strip().rstrip(";")
                fm = re.match(r"^([A-Za-z0-9_]+)(\??)\s*:\s*(.+)$", line)
                if fm:
                    fields.append(f"{fm.group(1)}{fm.group(2)}: {fm.group(3)}")
            schemas.append(
                SchemaItem(
                    name=name,
                    kind="model",
                    signature=f"model {name}",
                    fields=fields,
                )
            )

        return FileAstOutline(
            path=str(file_path),
            schemas=schemas,
            dependencies=deps,
            exports=[s.name for s in schemas],
        )

    def get_file_outline(self, file_path: str, root_path: str = ".") -> FileAstOutline:
        abs_p = Path(file_path)
        if not abs_p.is_absolute():
            abs_p = (Path(root_path) / file_path).resolve()

        if not abs_p.exists():
            return FileAstOutline(path=str(file_path))

        if abs_p.suffix == ".tsp":
            return self._parse_typespec_outline(str(abs_p))

        # 1. Pure AST Extraction
        pure_ast_data = self.extractor.extract_file(str(abs_p))
        if pure_ast_data.get("error"):
            return FileAstOutline(path=str(file_path))

        # 2. View Filtering (Progressive Disclosure)
        if abs_p.suffix == ".py":
            return filter_python_ast(pure_ast_data)
        else:
            return filter_polyglot_ast(pure_ast_data)

    def get_directory_outline(self, dir_path: str, root_path: str = ".") -> list[FileAstOutline]:
        abs_p = Path(dir_path)
        if not abs_p.is_absolute():
            abs_p = (Path(root_path) / dir_path).resolve()

        if not abs_p.exists() or not abs_p.is_dir():
            return []

        outlines: list[FileAstOutline] = []

        # Polyglot files via ast-grep outline
        cmd = [self.bin_path, "outline", "--items", "all", "--json=compact", str(abs_p)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                for entry in data:
                    pure_entry = {
                        "language": entry.get("language", "unknown"),
                        "file_path": entry.get("path", ""),
                        "items": entry.get("items", []),
                    }
                    filtered = filter_polyglot_ast(pure_entry)
                    outlines.append(filtered)
        except Exception:
            pass

        # Handle Python files if present in the directory
        for py_file in abs_p.rglob("*.py"):
            if any(part in IGNORED_TREE_NAMES for part in py_file.parts):
                continue
            if not any(o.path == str(py_file) for o in outlines):
                outlines.append(self.get_file_outline(str(py_file), root_path))

        # Handle TypeSpec files if present in the directory
        for tsp_file in abs_p.rglob("*.tsp"):
            if not any(o.path == str(tsp_file) for o in outlines):
                outlines.append(self._parse_typespec_outline(str(tsp_file)))

        return outlines

    def inspect_schema(self, file_path: str, schema_name: str, root_path: str = ".") -> dict:
        """Pulls exact declaration, fields, and types of a target schema without method bodies."""
        abs_p = Path(file_path)
        if not abs_p.is_absolute():
            abs_p = (Path(root_path) / file_path).resolve()

        if not abs_p.exists():
            return {"error": f"File not found: {file_path}", "schema": schema_name}

        outline = self.get_file_outline(str(abs_p), root_path)

        # For TypeScript / Polyglot, attempt ast-grep structural match for exact struct fields
        if abs_p.suffix in (".ts", ".tsx", ".js", ".jsx"):
            patterns = [
                f"export const {schema_name} = Schema.Struct({{ $$$FIELDS }})",
                f"const {schema_name} = Schema.Struct({{ $$$FIELDS }})",
                f"export interface {schema_name} {{ $$$FIELDS }}",
                f"interface {schema_name} {{ $$$FIELDS }}",
                f"export type {schema_name} = {{ $$$FIELDS }}",
                f"type {schema_name} = {{ $$$FIELDS }}",
            ]
            for p in patterns:
                cmd = [self.bin_path, "run", "-p", p, "--json=compact", str(abs_p)]
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
                    if proc.returncode == 0 and proc.stdout.strip():
                        matches = json.loads(proc.stdout)
                        if matches:
                            m = matches[0]
                            raw_text = m.get("text", "")
                            fields_meta = m.get("metaVariables", {}).get("multi", {}).get("FIELDS", [])
                            parsed_fields = []
                            for fm in fields_meta:
                                f_text = fm.get("text", "").strip().rstrip(",")
                                if f_text and ":" in f_text:
                                    parts = f_text.split(":", 1)
                                    name_part = parts[0].strip()
                                    type_part = parts[1].strip()
                                    opt = "optional" in type_part or name_part.endswith("?")
                                    parsed_fields.append({
                                        "name": name_part.rstrip("?"),
                                        "type": type_part,
                                        "optional": opt,
                                    })
                            return {
                                "file": str(file_path),
                                "schema": schema_name,
                                "kind": "struct" if "Struct" in p else ("interface" if "interface" in p else "type"),
                                "definition": raw_text,
                                "fields": parsed_fields,
                            }
                except Exception:
                    continue

        # Fallback to Zoom Level 3 Filter on the extracted outline
        return AstViewFilter.zoom_level_3_inspect(outline, schema_name)

    def find_dependencies(self, symbol_or_path: str, root_path: str = ".") -> dict:
        """Traces inbound and outbound dependencies across the indexed codebase."""
        abs_root = Path(root_path).resolve()
        is_path = "/" in symbol_or_path or symbol_or_path.endswith((".ts", ".js", ".tsp", ".py"))

        outbound: list[dict] = []
        inbound: list[dict] = []

        if is_path:
            outline = self.get_file_outline(symbol_or_path, str(abs_root))
            for dep in outline.dependencies:
                outbound.append({
                    "source": dep.source,
                    "imported_symbols": dep.imported_symbols,
                    "is_relative": dep.is_relative,
                })
            file_base = Path(symbol_or_path).stem.replace(".schema", "")
            search_term = file_base
        else:
            search_term = symbol_or_path

        cmd = [
            "rg", "-l",
            "--glob", "!node_modules/**",
            "--glob", "!.git/**",
            "--glob", "!.venv/**",
            "--glob", "!.jev/**",
            "--glob", "!dist/**",
            "--glob", "!build/**",
            re.escape(search_term),
            str(abs_root),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            if proc.returncode == 0:
                for match_file in proc.stdout.splitlines():
                    rel_p = str(Path(match_file).relative_to(abs_root))
                    if is_path and rel_p == symbol_or_path.lstrip("./"):
                        continue
                    inbound.append({"file": rel_p})
        except Exception:
            pass

        return {
            "target": symbol_or_path,
            "is_path": is_path,
            "outbound_dependencies": outbound,
            "inbound_dependents_count": len(inbound),
            "inbound_dependents": inbound[:25],
        }
